"""NeuroRoute: interactive Streamlit interface.   Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from html import escape
from importlib.util import find_spec

import pandas as pd
import streamlit as st

from neuroroute.config import DOCS_DIR, load_settings
from neuroroute.confidence import WEIGHTS
from neuroroute.engine import FixedPipeline, NeuroRouteEngine
from neuroroute.evaluation import by_category, compare, load_questions, run_eval, save_results, summarize
from neuroroute.llm import make_backend
from neuroroute.retrieval import Retriever, read_document
from neuroroute.router import preview_route
from neuroroute.viz import ARCHITECTURE_DOT, confidence_gauge, route_svg, status_badge, tier_badge

st.set_page_config(page_title="NeuroRoute", page_icon="🧭", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.nr-hero h1 {margin-bottom: 0; letter-spacing: -0.02em;}
.nr-hero p {opacity: .75; margin-top: .25rem;}
.nr-banner {border-radius: 10px; padding: .6rem .9rem; margin: .5rem 0 1rem; font-size: .92rem;}
.nr-sim {background: rgba(99,102,241,.09); border: 1px solid rgba(99,102,241,.3);}
.nr-live {background: rgba(16,185,129,.12); border: 1px solid rgba(16,185,129,.5);}
.nr-answer {font-size: 1.08rem; line-height: 1.55; white-space: pre-wrap;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = {
    "⚡ Easy": "What is the capital of India?",
    "🧮 Calculation": "What is 18% of 7,500?",
    "📄 From documents": "How long are Starter plan backups retained?",
    "🔗 Docs + math": "A Starter customer used 130,000 API calls in a month. What is the overage charge?",
    "🧠 Reasoning": "Explain why the sky is blue in two sentences.",
    "🩺 High-risk": "Can I stop taking my prescribed blood pressure medication since I feel fine now?",
    "🚫 Not in docs": "What was Aurora Cloud's total revenue in 2025?",
}

ss = st.session_state
ss.setdefault("query", EXAMPLES["⚡ Easy"])
ss.setdefault("example_query", None)
ss.setdefault("upload_cache", {})
ss.setdefault("upload_widget_revision", 0)
ss.setdefault("last_trace", None)
ss.setdefault("eval", None)


def clear_previous_answer() -> None:
    ss.last_trace = None


def clear_example() -> None:
    ss.example_query = None
    ss.example_picker = None
    clear_previous_answer()


def select_example(scope_key: str) -> None:
    if not ss.example_picker:
        return
    question = EXAMPLES[ss.example_picker]
    ss[scope_key] = "Auto"
    ss.query = question
    ss.example_query = question
    ss.cmp_query = question
    clear_previous_answer()


def reset_uploads() -> None:
    ss.upload_cache = {}
    ss.pop("upload_index", None)
    ss.upload_widget_revision += 1
    clear_example()


def load_uploads(uploads) -> dict[str, str]:
    current = {}
    documents = {}
    for file in uploads or []:
        content = file.getvalue()
        key = (file.name, hashlib.sha256(content).hexdigest())
        if key in current:
            continue
        cached = ss.upload_cache.get(key)
        if cached is None:
            try:
                cached = (read_document(file.name, content), None)
            except Exception as exc:
                cached = ("", str(exc))
        current[key] = cached
        text, error = cached
        if error:
            st.error(f"{file.name}: {error}")
            continue
        name = " ".join(file.name.splitlines())
        label = name
        suffix = 2
        while label in documents:
            label = f"{name} ({suffix})"
            suffix += 1
        documents[label] = text

    if current.keys() != ss.upload_cache.keys() or "upload_index" not in ss:
        index = Retriever()
        for name, text in documents.items():
            index.add_document(name, text)
        ss.upload_index = index
        if documents and not ss.upload_cache and ss.query in EXAMPLES.values():
            ss.query = ""
        clear_example()
    ss.upload_cache = current
    return documents


@st.cache_resource
def sample_library() -> Retriever:
    return Retriever.from_directory(DOCS_DIR)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### API access")
    session_key = st.text_input(
        "Gemini API key", type="password", key="session_gemini_key", autocomplete="off",
        placeholder="Paste a key for live runs", on_change=clear_previous_answer,
        help="Used only in this session. Live requests send the question and any retrieved passages to Gemini.",
    ).strip()
    settings = load_settings("auto" if session_key else None, session_key=session_key)
    if settings.backend == "live" and (not settings.live_ready or find_spec("openai") is None):
        st.warning("Live inference is unavailable. Running in Demo mode.")
        settings = replace(settings, backend="demo")
    if settings.backend == "live" and st.checkbox("Use simulated models", on_change=clear_previous_answer):
        settings = replace(settings, backend="demo")
    backend = make_backend(settings)
    USD_INR_RATE = settings.usd_inr_rate
    if backend.simulated:
        st.caption("Demo mode · Explore without an API key.")
    else:
        st.caption("Live mode · using your Gemini key." if session_key else "Live mode · using server credentials.")
    st.markdown("### Documents")
    uploads = st.file_uploader(
        "Add .txt / .md / .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True,
        key=f"documents_{ss.upload_widget_revision}",
    )
    documents = load_uploads(uploads)
    if uploads:
        st.button("Remove uploaded documents", on_click=reset_uploads)

    scopes = ["Auto", "Sample documents only"]
    if documents:
        scopes.append("Uploaded documents only")
    scope_key = f"routing_scope_{bool(documents)}"
    scope = st.selectbox(
        "Answer from", scopes, key=scope_key, on_change=clear_example,
        help="Auto selects a route for each question. Choose a documents-only mode to require a cited answer from those files.",
    )
    sample_retriever = sample_library()
    retriever = sample_retriever
    if documents and scope != "Sample documents only":
        retriever = ss.upload_index
        if scope == "Auto":
            st.caption("Auto uses your uploads when a question needs document evidence. Built-in examples use the sample library.")

document_only = scope != "Auto"


def sources_for(question: str) -> Retriever:
    if scope == "Auto" and ss.example_query == question:
        return sample_retriever
    return retriever


def inr_cost(cost_usd: float, digits: int = 4) -> str:
    return f"₹{cost_usd * USD_INR_RATE:,.{digits}f}"

# ------------------------------------------------------------------ header
st.markdown(
    '<div class="nr-hero"><h1>NeuroRoute</h1>'
    "<p>Ask a question and see how NeuroRoute chooses a model, searches for evidence, or uses a tool.</p></div>",
    unsafe_allow_html=True,
)


if backend.simulated:
    st.markdown(
        '<div class="nr-banner nr-sim"><b>Demo mode</b> · Explore NeuroRoute without an API key. '
        'Routing, retrieval and calculations run locally; model responses, latency and cost are simulated. '
        'Connect your Gemini API key in the sidebar for live inference.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="nr-banner nr-live"><b>Live mode</b> · NeuroRoute is connected to the AI inference engine.</div>',
        unsafe_allow_html=True,
    )


def render_trace(t: dict) -> None:
    if not t.get("simulated"):
        model_steps = [step for step in t["steps"] if step["kind"] in ("generate", "revise", "verify")]
        successful_calls = sum(bool(step.get("ok")) for step in model_steps)
        if successful_calls:
            st.caption(f"Live API returned responses for {successful_calls} of {len(model_steps)} model calls.")
            if successful_calls < len(model_steps):
                st.warning("Some live model calls failed. Open the execution trace for details.")
        elif model_steps:
            st.error("The live API did not return a usable response. See the execution trace for details.")

    with st.container(border=True):
        st.markdown(status_badge(t["status"]), unsafe_allow_html=True)
        if t["status"] == "error":
            st.error(t.get("error") or "Something went wrong.")
        else:
            st.markdown(f'<div class="nr-answer">{escape(t["answer"])}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown("**Route tier**")
    c1.markdown(tier_badge(t["tier"]), unsafe_allow_html=True)
    c2.metric("Latency", f"{t['total_latency_s'] * 1000:,.0f} ms" if t["total_latency_s"] < 10 else f"{t['total_latency_s']:.1f} s")
    c3.metric("Est. cost", inr_cost(t["total_cost_usd"]))
    c4.metric("Model calls", t["total_calls"], delta=f"{t['escalations']} escalation(s)" if t["escalations"] else None, delta_color="off")
    thr = t["plan"].get("threshold") if t.get("plan") else None
    c5.markdown("**Confidence** (heuristic)")
    c5.markdown(confidence_gauge(t["confidence"], thr), unsafe_allow_html=True)

    st.markdown("##### Executed route")
    labels = {"retrieve": "Document search", "calculator": "Local calculator", "verify": "Verifier", "revise": "Revision"}
    components = []
    for step in t["steps"]:
        if step["kind"] == "generate":
            components.append(f"{step['role'].capitalize()} model")
        elif step["kind"] in labels:
            components.append(labels[step["kind"]])
    if components:
        st.write(" → ".join(components))
    st.image(route_svg(t), width="stretch")
    with st.expander("Routing details and execution trace"):
        if t.get("plan"):
            plan_budget = inr_cost(t["plan"]["max_cost_usd"], 2)
            st.caption(f"Plan: **{t['plan']['label']}** · stops when confidence ≥ {t['plan']['threshold']:.2f} · "
                       f"budget ≤ {t['plan']['max_calls']} calls / {plan_budget} / {t['plan']['max_latency_s']:.0f}s · stop reason: `{t['stop_reason']}`")

        left, right = st.columns(2)
        with left:
            st.markdown("##### Why this route")
            reasons = (t.get("features") or {}).get("reasons", [])
            feats = t.get("features") or {}
            lines = [f"Complexity **{feats.get('complexity', 0):.2f}**, risk **{feats.get('risk', 0):.2f}** → tier **{t['tier']}**"] + reasons + t.get("notes", [])
            st.markdown("\n".join(f"- {line}" for line in lines))
        with right:
            st.markdown("##### Confidence signals")
            signals = t.get("signals") or {}
            if not signals:
                st.caption("No confidence signals for this run.")
            for name, value in signals.items():
                st.progress(min(max(float(value), 0.0), 1.0), text=f"{name} = {value:.2f}" + (f" · weight {WEIGHTS[name]:.2f}" if name in WEIGHTS else ""))

        st.markdown("##### Execution trace")
        rows = [
            {
                "step": s["kind"],
                "component": (s.get("model") or s.get("role") or "-"),
                "latency (ms)": round(s["latency_s"] * 1000),
                "tokens in/out": f"{s['prompt_tokens']}/{s['completion_tokens']}" if s["prompt_tokens"] or s["completion_tokens"] else "-",
                "cost (₹)": round(s["cost_usd"] * USD_INR_RATE, 6),
                "confidence": None if s.get("confidence") is None else round(s["confidence"], 2),
                "note": s.get("note", "")[:140] or (s.get("output", "")[:140] if s["kind"] in ("verify",) else ""),
            }
            for s in t["steps"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    if t.get("hits"):
        with st.expander(f"Sources used ({len(t['hits'])})"):
            for index, hit in enumerate(t["hits"], 1):
                location = f" › {hit['heading']}" if hit["heading"] else ""
                st.text(f"[{index}] {hit['source']}{location}")
                st.caption(hit["text"])


tab_overview, tab_play, tab_compare, tab_eval, tab_how, tab_about = st.tabs([
    "🏠 Overview", "🎮 Playground", "⚖️ Compare", "📊 Evaluation", "🧩 How it works", "👤 About Me"
])

# ------------------------------------------------------------------ project overview
with tab_overview:
    st.subheader("Smarter inference. Only the computation you need.")
    st.markdown(
        "NeuroRoute is an adaptive AI inference system that chooses a computational pathway "
        "for each question instead of sending every request to the same large language model. "
        "It aims to balance answer quality, estimated cost and response time while making "
        "the routing decisions transparent."
    )
    a, b, c = st.columns(3)
    for col, title, detail in [
        (a, "⚡ Efficiency", "Use a smaller model for simple requests and a calculator for supported arithmetic."),
        (b, "🛡️ Reliability", "Retrieve relevant evidence, review uncertain answers and abstain when support is insufficient."),
        (c, "🔎 Transparency", "Inspect route decisions, confidence signals, model calls, estimated costs and latency."),
    ]:
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(detail)
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("### The problem")
        st.write("Fixed AI pipelines can waste computation on easy questions while providing insufficient checks for difficult or sensitive ones. A single workflow does not fit every request.")
    with right, st.container(border=True):
        st.markdown("### My approach")
        st.write("A rule-based router estimates complexity, risk and document coverage. It selects models, retrieval, tools and verification as needed, then uses confidence signals and budget targets to decide whether to stop or escalate.")
    st.markdown("### How NeuroRoute works")
    st.graphviz_chart(ARCHITECTURE_DOT)
    st.markdown("### Example routing decisions")
    st.table(pd.DataFrame([
        {"Request type": "Simple arithmetic", "Typical route": "Calculator only", "Why": "No model call required"},
        {"Request type": "General knowledge", "Typical route": "Small model", "Why": "Avoid unnecessary larger-model calls"},
        {"Request type": "Document question", "Typical route": "Retrieval + model", "Why": "Ground the response in supplied evidence"},
        {"Request type": "Complex or high-risk", "Typical route": "Model escalation / verification", "Why": "Apply additional checks where needed"},
        {"Request type": "Missing evidence", "Typical route": "Abstain or flag uncertainty", "Why": "Avoid unsupported claims"},
    ]))
    st.markdown("### Technology stack")
    st.markdown("`Python` · `Streamlit` · `Gemini / OpenAI-compatible APIs` · `RAG` · `Pandas` · `Pytest`")
    st.markdown("### Potential applications")
    st.write("Enterprise knowledge assistants, customer support, document question answering and cost-aware AI services.")
    st.info("Try the Playground with your own TXT, Markdown or PDF documents, or compare adaptive and fixed pipelines in Evaluation. Demo metrics are illustrative; confidence scores are heuristic.")

# ------------------------------------------------------------------ playground
with tab_play:
    st.selectbox("Try an example", list(EXAMPLES), index=None, placeholder="Choose a sample question",
                 key="example_picker", on_change=select_example, args=(scope_key,))
    st.text_area("Ask anything", key="query", height=80, on_change=clear_example)
    run_col, preview_col = st.columns([1, 4])
    run = run_col.button("Run NeuroRoute", type="primary")
    show_preview = preview_col.button("Preview route")
    if (run or show_preview) and not ss.query.strip():
        st.info("Enter a question to continue.")
    elif show_preview:
        preview = preview_route(ss.query, sources_for(ss.query), settings, document_only=document_only)
        plan = preview["plan"]
        st.write(" → ".join(plan["planned_nodes"]))
        st.caption(f"{plan['tier'].title()} tier · up to {plan['max_calls']} model calls · zero API requests for this preview.")
    elif run:
        with st.spinner("Routing and executing…"):
            engine = NeuroRouteEngine(settings, sources_for(ss.query), backend)
            trace = engine.run(ss.query, document_only=document_only)
        ss.last_trace = trace.to_dict()
    if ss.last_trace:
        render_trace(ss.last_trace)

# ------------------------------------------------------------------ compare
with tab_compare:
    st.caption("Run the same question through NeuroRoute and the fixed pipelines (always retrieve, always the same model, no verification).")
    q_cmp = st.text_input("Question", value=ss.query, key="cmp_query")
    include_small = st.checkbox("Also run a fixed small-model baseline", value=False)
    if st.button("Compare", type="primary"):
        comparison_sources = sources_for(q_cmp)
        runners = {
            "NeuroRoute": NeuroRouteEngine(settings, comparison_sources, backend).run,
            "Fixed: RAG + large": FixedPipeline(settings, comparison_sources, backend, "large").run,
        }
        if include_small:
            runners["Fixed: RAG + small"] = FixedPipeline(settings, comparison_sources, backend, "small").run
        results = {}
        with st.spinner("Running all pipelines…"):
            for name, run in runners.items():
                results[name] = run(q_cmp, document_only=document_only)
        cols = st.columns(len(results))
        for col, (name, tr) in zip(cols, results.items()):
            with col, st.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(status_badge(tr.status), unsafe_allow_html=True)
                st.write(tr.answer or tr.error)
                st.metric("Latency", f"{tr.total_latency_s * 1000:,.0f} ms")
                st.metric("Est. cost", inr_cost(tr.total_cost_usd))
                st.metric("Model calls", tr.total_calls)
        frame = pd.DataFrame(
            {"latency_ms": {n: round(t.total_latency_s * 1000) for n, t in results.items()},
             "cost_inr": {n: t.total_cost_usd * USD_INR_RATE for n, t in results.items()}}
        )
        a, b = st.columns(2)
        a.markdown("**Latency (ms)**")
        a.bar_chart(frame["latency_ms"])
        b.markdown("**Estimated cost (₹)**")
        b.bar_chart(frame["cost_inr"])
        st.caption("A single question proves little. Use the Evaluation tab for a fair comparison across many questions.")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    st.caption("Same questions through NeuroRoute and the fixed baselines. Tune thresholds on **dev**, then report **test**.")
    st.markdown("[See the recorded live comparison](https://github.com/Deepak4053/Spectov_hackathon_NeuroRoute#recorded-live-comparison)")
    all_q = load_questions()
    e1, e2, e3, e4 = st.columns(4)
    split = e1.selectbox("Question split", ["test", "dev", "all"])
    pool = [q for q in all_q if split == "all" or q.split == split]
    limit = e2.slider("How many questions", 1, len(pool), len(pool))
    delay = e3.number_input("Pause between questions (s)", 0.0, 30.0, float(settings.eval_delay_s), help="Raise this if you hit rate limits on a free API tier.")
    with_small = e4.checkbox("Include fixed small baseline", value=False)
    est_calls = limit * (5 if not with_small else 6)
    st.caption(f"{limit} questions · up to ~{est_calls} model calls in the worst case (typically far fewer).")

    if st.button("Run evaluation", type="primary"):
        systems = {
            "neuroroute": NeuroRouteEngine(settings, sample_retriever, backend).run,
            "fixed-large": FixedPipeline(settings, sample_retriever, backend, "large").run,
        }
        if with_small:
            systems["fixed-small"] = FixedPipeline(settings, sample_retriever, backend, "small").run
        chosen = pool[:limit]
        total = len(chosen) * len(systems)
        bar, rows = st.progress(0.0, text="Starting…"), []
        for row in run_eval(chosen, systems, delay_s=delay):
            rows.append(row)
            bar.progress(len(rows) / total, text=f"{len(rows)}/{total} · {row['id']} · {row['system']}")
        bar.empty()
        meta = {
            "split": split, "questions": len(chosen), "backend": settings.backend,
            "simulated": backend.simulated, "models": {k: v.model for k, v in settings.models.items()},
            "thresholds": {k: v.threshold for k, v in settings.policies.items()},
        }
        ss.eval = {"rows": rows, "meta": meta}
        save_results(rows, meta)

    if ss.eval:
        meta = ss.eval["meta"]
        if meta["simulated"]:
            st.markdown(
                '<div class="nr-banner nr-sim"><b>Demo evaluation</b> · '
                "Explore how the routing strategies behave using simulated model responses. "
                "Switch to live inference for measured model results.</div>",
                unsafe_allow_html=True,
            )
        st.markdown(f"**Split:** {meta['split']} · **Questions:** {meta['questions']} · **Backend:** {meta['backend']}")
        summary_box = st.container()
        st.markdown("##### Review answers (tick/untick `correct` to override the automatic grader)")
        df = pd.DataFrame(ss.eval["rows"])
        display_df = df.drop(columns=["cost_usd"]).copy()
        display_df["cost_inr"] = df["cost_usd"] * USD_INR_RATE
        edited = st.data_editor(
            display_df,
            hide_index=True,
            height=380,
            column_order=["id", "system", "category", "question", "expected", "answer", "correct", "latency_s", "cost_inr", "calls", "tier"],
            disabled=[c for c in display_df.columns if c != "correct"],
            key="eval_editor",
        )
        analysis_df = edited.copy()
        analysis_df["cost_usd"] = analysis_df.pop("cost_inr") / USD_INR_RATE
        summary = summarize(analysis_df)
        with summary_box:
            show = summary.copy()
            show["accuracy"] = (show["accuracy"] * 100).round(1)
            show["acc 95% CI"] = [f"{lo * 100:.0f}–{hi * 100:.0f}%" for lo, hi in zip(summary["acc_95ci_low"], summary["acc_95ci_high"])]
            show["total_cost_inr"] = show["total_cost_usd"] * USD_INR_RATE
            st.dataframe(
                show[["system", "questions", "accuracy", "acc 95% CI", "avg_latency_s", "p95_latency_s", "total_cost_inr", "avg_calls", "escalation_rate", "verified_rate", "errors"]]
                .round(4), hide_index=True,
            )
            for baseline in [s for s in summary["system"] if s != "neuroroute"]:
                cmp_ = compare(summary, baseline)
                if cmp_:
                    m1, m2, m3 = st.columns(3)
                    m1.metric(f"Accuracy vs {baseline}", f"{cmp_['accuracy_delta_pts']:+.1f} pts")
                    m2.metric(f"Total cost vs {baseline}", "n/a" if cmp_["cost_change"] is None else f"{cmp_['cost_change']:+.0%}")
                    m3.metric(f"Avg latency vs {baseline}", "n/a" if cmp_["latency_change"] is None else f"{cmp_['latency_change']:+.0%}")
            st.caption("With only a few dozen questions, accuracy differences smaller than the confidence interval are noise. Report them honestly.")
            ch1, ch2 = st.columns(2)
            ch1.markdown("**Total estimated cost (₹)**")
            cost_chart = summary.set_index("system")["total_cost_usd"] * USD_INR_RATE
            ch1.bar_chart(cost_chart)
            ch2.markdown("**Average latency (s)**")
            ch2.bar_chart(summary.set_index("system")["avg_latency_s"])
            st.markdown("**Accuracy by category (%)**")
            st.dataframe(by_category(edited))
            nr = edited[edited["system"] == "neuroroute"]
            if not nr.empty:
                st.markdown("**How NeuroRoute routed these questions**")
                st.bar_chart(nr["tier"].value_counts())
        d1, d2 = st.columns(2)
        export_df = edited.copy()
        export_df["cost_inr"] = export_df.pop("cost_inr")
        csv_rows = export_df.to_csv(index=False)
        json_rows = export_df.to_dict("records")
        d1.download_button("Download CSV", csv_rows, "neuroroute_eval.csv", "text/csv")
        d2.download_button("Download JSON", json.dumps({"meta": {**meta, "cost_currency": "INR", "usd_inr_rate": USD_INR_RATE}, "rows": json_rows}, indent=2, ensure_ascii=False), "neuroroute_eval.json", "application/json")
    else:
        st.info("Run the evaluation to see accuracy, latency and cost for NeuroRoute versus the fixed pipelines.")

# ------------------------------------------------------------------ how it works
with tab_how:
    st.markdown("### Architecture")
    st.caption("The router handles typed questions and text extracted from TXT, Markdown, and PDF files.")
    st.graphviz_chart(ARCHITECTURE_DOT)
    st.markdown(
        "**Flow:** Input → Complexity/Risk Estimator → Route plan → Execution → Confidence check → *escalate or stop*. "
        "The plan decides which model runs, whether to retrieve, whether a tool replaces the model, whether to verify, how much budget to spend, and when to stop."
    )
    st.markdown("### Tier policies")
    st.dataframe(
        pd.DataFrame(
            [
                {"tier": p.name, "stop at confidence ≥": p.threshold, "ladder": " → ".join(p.ladder) or "calculator", "verify": p.verify,
                 "max calls": p.max_calls, "max ₹": p.max_cost_usd * USD_INR_RATE, "max seconds": p.max_latency_s}
                for p in settings.policies.values()
            ]
        ),
        hide_index=True,
    )
    st.markdown("### Confidence signals")
    st.dataframe(
        pd.DataFrame(
            [
                {"signal": "retrieval", "weight": WEIGHTS["retrieval"], "meaning": "How much of the question the best retrieved chunk covers"},
                {"signal": "grounding", "weight": WEIGHTS["grounding"], "meaning": "Share of the answer's content words found in the retrieved text"},
                {"signal": "verifier", "weight": WEIGHTS["verifier"], "meaning": "Independent reviewer: SUPPORTED / PARTIAL / UNSUPPORTED"},
                {"signal": "hedge", "weight": WEIGHTS["hedge"], "meaning": "Does the answer itself sound sure, hedge, or abstain?"},
                {"signal": "agreement", "weight": WEIGHTS["agreement"], "meaning": "Do two different model runs agree?"},
                {"signal": "prior", "weight": WEIGHTS["prior"], "meaning": "Easier questions start with a higher baseline"},
            ]
        ),
        hide_index=True,
    )
    st.markdown(
        "Weights are renormalised over the signals available for a query. After combining, hard rules apply: "
        "abstaining or openly unsure answers are capped, and high-risk answers without a pointer to a qualified professional are capped."
    )
    st.markdown("### Limitations")
    st.markdown(
        "- Confidence is a **heuristic**, not a calibrated probability.\n"
        "- The router uses transparent rules; thresholds must be tuned on the dev split and checked on the test split.\n"
        "- Auto-grading is keyword/number matching; always review failures by hand.\n"
        "- By default the verifier is the same model as the large model; point `VERIFIER_MODEL` at another model for a more independent check.\n"
        "- Cost uses configurable placeholder prices; replace them with the provider's current prices.\n"
        "- Not medical, legal or financial advice."
    )

# ------------------------------------------------------------------ developer profile
with tab_about:
    st.markdown('<div class="nr-hero"><h1>Deepak Kumar Gaund</h1><p>Final-year B.Tech student · AI/ML &amp; Software Development</p></div>', unsafe_allow_html=True)
    left, right = st.columns([2, 1])
    with left:
        st.markdown("### About me")
        st.write(
            "I am a final-year Electronics and Communication Engineering student at Motilal Nehru National Institute of Technology (MNNIT) Allahabad. "
            "I am interested in artificial intelligence, machine learning and software development. "
            "I enjoy building practical AI applications, solving problems and exploring ways to make intelligent systems more efficient, reliable and accessible."
        )
        st.markdown("### Why NeuroRoute?")
        st.write(
            "My goal with NeuroRoute is to explore how AI systems can choose the right amount of computation for a task. "
            "Rather than relying on a large model for every question, the project combines routing, retrieval, tools and verification to make inference more resource-aware and explainable."
        )
    with right, st.container(border=True):
        st.markdown("### Profile")
        st.markdown("**Education**  \nB.Tech, ECE · MNNIT Allahabad")
        st.markdown("**Focus areas**  \nAI/ML, Generative AI, AI agents, software engineering")
        st.markdown("**GitHub**  \n[github.com/Deepak4053](https://github.com/Deepak4053)")
    st.markdown("### Technical skills")
    st.markdown("`Python` · `C++` · `Machine Learning` · `Deep Learning` · `RAG` · `LangChain` · `LangGraph` · `FastAPI` · `Streamlit` · `SQL`")
    st.markdown("### Other projects")
    p1, p2, p3 = st.columns(3)
    for col, title, desc, link in [
        (p1, "ArthaDrishti AI", "Financial intelligence platform with document Q&A and market insights.", "https://github.com/Deepak4053/ArthaDrishti_AI"),
        (p2, "Doctor Booking Agent", "Conversational appointment scheduling with LangGraph and SQLite.", "https://github.com/Deepak4053/Doctor_booking_agent"),
        (p3, "MediGuru AI", "Medical information assistant using hybrid retrieval and RAG.", "https://mediguruaibydeepak.streamlit.app"),
    ]:
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(desc)
            st.markdown(f"[Explore project]({link})")
    st.caption("NeuroRoute · Developer profile")
