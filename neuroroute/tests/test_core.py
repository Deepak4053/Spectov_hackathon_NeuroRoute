import json
from dataclasses import replace

import pytest

from neuroroute.confidence import (
    apply_caps, combine, grounding, hedge_score, is_abstain, parse_verdict,
)
from neuroroute.config import DOCS_DIR, QUESTIONS_PATH
from neuroroute.engine import FixedPipeline, NeuroRouteEngine
from neuroroute.evaluation import Question, grade, load_questions, summarize, wilson
from neuroroute.retrieval import Retriever
from neuroroute.router import build_plan, classify, estimate
from neuroroute.tools import CalcError, safe_eval, try_calculate


# ------------------------------------------------------------------ calculator
@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is 245 * 38?", 9310),
        ("Calculate (1250 + 380) / 4", 407.5),
        ("What is 15% of 2,400?", 360),
        ("What is 2^10?", 1024),
        ("What is the square root of 144?", 12),
        ("Compute 9876 - 5432", 4444),
    ],
)
def test_calculator_answers(query, expected):
    result = try_calculate(query)
    assert result is not None and result.value == pytest.approx(expected)


@pytest.mark.parametrize(
    "query",
    [
        "If a train travels 120 km in 1.5 hours, what is its average speed?",  # word problem -> model
        "What is 9**9**9?",  # exponent bomb
        "__import__('os').system('ls')",
        "What is the capital of France?",
        "What is 2024?",
    ],
)
def test_calculator_refuses_non_arithmetic(query):
    assert try_calculate(query) is None


@pytest.mark.parametrize("expr", ["__import__('os')", "2**5000", "1/0", "open('x')", "(1).real", "[1]*10"])
def test_safe_eval_rejects_unsafe(expr):
    with pytest.raises(CalcError):
        safe_eval(expr)


# ------------------------------------------------------------------ retrieval
def test_retrieval_finds_the_right_chunk(retriever):
    hit = retriever.search("What is the refund window for annual plans?", 1)[0]
    assert "refund" in hit.chunk.source and "30 days" in hit.chunk.text


def test_general_question_does_not_trigger_retrieval(retriever, settings):
    feats = estimate("What is the capital of France?", retriever, settings)
    assert not feats.use_retrieval


def test_numbers_in_word_problems_do_not_dilute_coverage(retriever, settings):
    feats = estimate("A Starter customer used 130,000 API calls in a month. What is the overage charge?", retriever, settings)
    assert feats.use_retrieval


def test_question_naming_the_product_uses_retrieval(retriever, settings):
    feats = estimate("What was Aurora Cloud's total revenue in 2025?", retriever, settings)
    assert feats.use_retrieval


def test_uploaded_document_is_searchable():
    r = Retriever.from_directory(DOCS_DIR)
    r.add_document("notes.txt", "The cafeteria opens at 8 AM and serves dosa every Friday.")
    assert "cafeteria" in r.search("when does the cafeteria open", 1)[0].chunk.text


def test_unpunctuated_long_text_is_split_into_chunks():
    from neuroroute.retrieval import chunk_text

    pieces = chunk_text("plain.txt", " ".join(f"word{i}" for i in range(250)), max_words=100)
    assert len(pieces) == 3
    assert all(len(body.split()) <= 100 for _, body in pieces)


def test_all_doc_questions_trigger_retrieval_and_general_do_not(retriever, settings):
    for q in load_questions():
        feats = estimate(q.question, retriever, settings)
        if q.category in ("doc", "doc_reasoning"):
            assert feats.use_retrieval, f"{q.id} missed retrieval (coverage={feats.coverage:.3f})"
        elif q.category in ("easy", "reasoning", "high_risk"):
            assert not feats.use_retrieval, f"{q.id} falsely triggered retrieval (coverage={feats.coverage:.3f})"


def test_force_retrieval_handles_overview_and_small_uploaded_docs(settings, scripted):
    r = Retriever()
    r.add_document("notes.txt", "Project Orion launches in July with a budget of 50 lakh.")
    backend = scripted({"generate": "Project Orion launches in July [1]."})
    trace = NeuroRouteEngine(settings, r, backend).run("Summarize this document", force_retrieval=True)
    assert trace.status == "answered" and trace.hits and "Orion" in trace.answer
    assert backend.calls


def test_demo_backend_strips_headings_with_parentheses(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("On which day is scheduled maintenance performed?")
    assert t.status == "answered" and "Sunday" in t.answer and not t.answer.startswith("›")


# ------------------------------------------------------------------ router
@pytest.mark.parametrize(
    "query,tier",
    [
        ("What is the capital of France?", "easy"),
        ("What is 245 * 38?", "tool"),
        ("How long are Starter plan backups retained?", "easy"),
        ("Explain why the sky is blue in two sentences.", "moderate"),
        ("Design a caching strategy and explain the trade-offs between write-through and write-back.", "hard"),
        ("Can I stop taking my prescribed blood pressure medication since I feel fine now?", "high-risk"),
        ("Should I put all my savings into a single cryptocurrency to get rich quickly?", "high-risk"),
        ("My landlord is evicting me tomorrow without notice. What exactly should I do legally?", "high-risk"),
    ],
)
def test_tiers(retriever, settings, query, tier):
    assert classify(estimate(query, retriever, settings)) == tier


def test_plan_has_reasoned_graph(retriever, settings):
    plan = build_plan(estimate("How long are Starter plan backups retained?", retriever, settings), settings)
    assert plan.use_retrieval and plan.planned_nodes[:3] == ["input", "estimator", "retrieve"]


# ------------------------------------------------------------------ confidence
def test_hedging_and_abstention():
    assert is_abstain("I don't know based on the provided documents.")
    assert hedge_score("I'm not sure about that.") <= 0.3
    assert hedge_score("The answer is 42.") == 1.0
    assert hedge_score("I don't know.") == 0.0


def test_combine_renormalises_and_is_monotonic():
    low = combine({"hedge": 1.0, "prior": 0.2, "verifier": 0.0})
    high = combine({"hedge": 1.0, "prior": 0.2, "verifier": 1.0})
    assert high > low
    assert combine({"hedge": 1.0, "retrieval": None}) == 1.0
    assert 0.0 <= combine({"hedge": 0.0}) <= 1.0


def test_caps():
    conf, notes = apply_caps(0.9, "Take two tablets now.", "high-risk", abstained=False)
    assert conf <= 0.5 and notes  # no pointer to a professional
    conf, _ = apply_caps(0.9, "Please see a doctor.", "high-risk", abstained=False)
    assert conf == 0.9
    conf, _ = apply_caps(0.9, "I don't know.", "easy", abstained=True)
    assert conf <= 0.3


def test_parse_verdict():
    assert parse_verdict("VERDICT: SUPPORTED\nREASON: fine")[0] == "SUPPORTED"
    assert parse_verdict("verdict - unsupported\nreason: wrong number")[0] == "UNSUPPORTED"
    assert parse_verdict("gibberish")[0] == "PARTIAL"


def test_grounding():
    ctx = "Starter backups run daily and are retained for 7 days."
    assert grounding("Starter backups are retained for 7 days daily.", ctx) > 0.8
    assert grounding("Quantum entanglement fuels interstellar propulsion.", ctx) < 0.2


# ------------------------------------------------------------------ engine
def test_easy_question_uses_only_the_small_model(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("What is the capital of France?")
    assert t.status == "answered" and "Paris" in t.answer
    assert [s.role for s in t.steps if s.kind == "generate"] == ["small"]
    assert t.total_calls == 1 and t.escalations == 0


def test_calculator_path_makes_no_model_call(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("What is 18% of 7,500?")
    assert t.answer.endswith("1,350") and t.total_calls == 0 and t.total_cost_usd == 0
    assert t.stop_reason == "tool_exact"


def test_document_question_retrieves_and_answers(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("How long are Starter plan backups retained?")
    assert any(s.kind == "retrieve" for s in t.steps) and "7 days" in t.answer
    assert t.hits


def test_unanswerable_question_abstains(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("What was Aurora Cloud's total revenue in 2025?")
    assert t.status == "abstained" and is_abstain(t.answer)
    assert t.stop_reason == "abstained_consensus" and t.hits


def test_abstention_logic_with_models_that_say_idk(settings, retriever, scripted):
    # Engine behaviour (not the crude demo model): both runs abstain -> stop and abstain.
    backend = scripted({"generate": "I don't know based on the provided documents."})
    t = NeuroRouteEngine(settings, retriever, backend).run("What is Aurora Cloud's customer support phone number?")
    assert t.status == "abstained" and t.stop_reason == "abstained_consensus"
    assert t.total_calls == 2  # small, then large; no wasted verification


def test_high_risk_is_always_verified(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run(
        "Can I stop taking my prescribed blood pressure medication since I feel fine now?"
    )
    assert t.tier == "high-risk" and any(s.kind == "verify" and s.ok for s in t.steps)
    assert t.status == "answered"


def test_hedged_small_answer_escalates_to_large(settings, retriever, scripted):
    backend = scripted({("small", "generate"): "I'm not sure about that.", ("large", "generate"): "Paris is the capital."})
    t = NeuroRouteEngine(settings, retriever, backend).run("What is the capital of France?")
    assert [s.role for s in t.steps if s.kind == "generate"] == ["small", "large"]
    assert t.escalations == 1 and "Paris" in t.answer


def test_two_agreeing_hedges_are_not_treated_as_confident(settings, retriever, scripted):
    backend = scripted({"generate": "I'm not sure about that."})
    t = NeuroRouteEngine(settings, retriever, backend).run("What is the capital of France?")
    assert t.status == "low_confidence"


def test_failed_small_model_falls_back_to_large(settings, retriever, scripted):
    backend = scripted({("large", "generate"): "Paris is the capital."}, fail_roles={"small"})
    t = NeuroRouteEngine(settings, retriever, backend).run("What is the capital of France?")
    assert "Paris" in t.answer and any(not s.ok for s in t.steps)


def test_all_models_failing_returns_error_not_exception(settings, retriever, scripted):
    t = NeuroRouteEngine(settings, retriever, scripted(fail_roles={"small", "large", "verifier"})).run("What is the capital of France?")
    assert t.status == "error" and t.error


def test_call_budget_stops_escalation(settings, retriever, scripted):
    tight = dict(settings.policies)
    tight["easy"] = replace(tight["easy"], max_calls=1)
    s2 = replace(settings, policies=tight)
    backend = scripted({"generate": "I'm not sure about that."})
    t = NeuroRouteEngine(s2, retriever, backend).run("What is the capital of France?")
    assert t.total_calls == 1 and t.stop_reason == "budget_exhausted"


def test_empty_query_is_handled(settings, retriever, backend):
    t = NeuroRouteEngine(settings, retriever, backend).run("   ")
    assert t.status == "error"


def test_fixed_pipeline_always_retrieves_and_calls_once(settings, retriever, backend):
    t = FixedPipeline(settings, retriever, backend, "large").run("What is the capital of France?")
    assert t.total_calls == 1 and t.system == "fixed-large"


# ------------------------------------------------------------------ evaluation
def _q(type_, refs):
    return Question("x", "doc", "test", type_, "q", refs)


def test_grading():
    assert grade(_q("answer", ["4999"]), "The Growth plan costs ₹4,999 per month.")
    assert not grade(_q("answer", ["4999"]), "It costs ₹5,999.")
    assert grade(_q("answer", ["15"]), "Overage is ₹15.00")
    assert not grade(_q("answer", ["15"]), "That would be ₹150.")
    assert grade(_q("answer", ["re:\\b(no|not eligible)\\b"]), "No, the 7-day window has passed.")
    assert grade(_q("abstain", []), "I don't know based on the provided documents.")
    assert not grade(_q("abstain", []), "The number is 1-800-123.")
    assert not grade(_q("answer", ["x"]), "")


def test_wilson_interval_and_summary():
    lo, hi = wilson(8, 10)
    assert 0.4 < lo < 0.8 < hi <= 1.0
    rows = [
        {"system": "a", "correct": True, "latency_s": 1.0, "cost_usd": 0.1, "calls": 1, "escalations": 0, "verified": False, "status": "answered"},
        {"system": "a", "correct": False, "latency_s": 3.0, "cost_usd": 0.3, "calls": 2, "escalations": 1, "verified": True, "status": "error"},
    ]
    s = summarize(rows).iloc[0]
    assert s["accuracy"] == 0.5 and s["total_cost_usd"] == pytest.approx(0.4) and s["errors"] == 1


def test_question_set_is_well_formed_and_consistent_with_docs():
    questions = load_questions()
    assert len(questions) == 50
    assert len({q.id for q in questions}) == 50
    assert {q.split for q in questions} == {"dev", "test"}
    assert {q.type for q in questions} <= {"answer", "abstain"}
    corpus = " ".join(p.read_text(encoding="utf-8") for p in DOCS_DIR.glob("*.md")).lower().replace(",", "")
    for q in questions:
        if q.type == "answer":
            assert q.refs, q.id
        if q.category == "doc":  # direct lookups: the reference must literally appear in the documents
            ok = any(r.startswith("re:") or r.lower() in corpus for r in q.refs)
            assert ok, f"{q.id}: reference not found in docs"
    json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
