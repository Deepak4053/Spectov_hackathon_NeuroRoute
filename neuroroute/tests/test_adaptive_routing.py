from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from neuroroute.engine import NeuroRouteEngine
from neuroroute.retrieval import Retriever
from neuroroute.viz import route_svg

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize("question", [
    "What is 18% of 7,500?",
    "What is the capital of India?",
    "How many hours are in a day?",
    "Explain cloud computing.",
    "What causes the aurora borealis?",
    "What is a credit card?",
    "What is the difference between HTTP and HTTPS?",
    "Compare debit cards and credit cards.",
    "Should I stop taking my prescribed blood pressure medication?",
])
def test_unrelated_questions_skip_document_search(question, settings, retriever, backend):
    with patch.object(retriever, "search", wraps=retriever.search) as search:
        trace = NeuroRouteEngine(settings, retriever, backend).run(question)
    assert trace.status != "error"
    assert not trace.hits and not trace.plan["use_retrieval"]
    search.assert_not_called()


def test_auto_grounds_questions_about_a_single_file(settings, backend):
    retriever = Retriever()
    retriever.add_document("workshop.txt", "The Atlas deadline is Friday. A quillon is a crossguard.")
    engine = NeuroRouteEngine(settings, retriever, backend)
    for question, expected in (
        ("What is the deadline?", "Friday"),
        ("What is a quillon?", "crossguard"),
        ("Summarize my uploaded file.", "Friday"),
    ):
        trace = engine.run(question)
        assert expected in trace.answer and "[1]" in trace.answer
        assert trace.hits[0]["source"] == "workshop.txt"
    missing = engine.run("According to my file, who discovered penicillin?")
    assert missing.stop_reason == "no_document_evidence" and missing.total_calls == 0


def test_playground_examples_release_document_only_mode():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.selectbox(key="routing_scope_False").select("Sample documents only").run()
    for example, expected in (
        ("🧮 Calculation", ["calculator"]),
        ("📄 From documents", ["retrieve", "small"]),
        ("⚡ Easy", ["small"]),
        ("🧠 Reasoning", ["small", "large"]),
        ("🩺 High-risk", ["large", "verify"]),
    ):
        app.button(key=f"ex_{example}").click().run()
        assert app.selectbox(key="routing_scope_False").value == "Auto"
        assert app.session_state["last_trace"] is None
        next(button for button in app.button if button.label == "Run NeuroRoute").click().run()
        assert not app.exception
        trace = app.session_state["last_trace"]
        assert (">Retrieve<" in route_svg(trace)) == ("retrieve" in expected)
        steps = trace["steps"]
        assert [s["role"] if s["kind"] == "generate" else s["kind"] for s in steps[1:]] == expected
