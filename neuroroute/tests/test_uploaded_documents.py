from io import BytesIO

from neuroroute.engine import FixedPipeline, NeuroRouteEngine
from neuroroute.retrieval import Retriever, read_document


def test_document_scope_reaches_low_overlap_uploaded_excerpt(settings, backend):
    retriever = Retriever()
    retriever.add_document(
        "atlas-training.txt",
        "The Atlas workshop is on 12 December. The kickoff time is 08:30 in Room Cedar.",
    )
    question = "What is the announced start time of the workshop in the uploaded file?"
    trace = NeuroRouteEngine(settings, retriever, backend).run(question, document_only=True)
    assert trace.features["use_retrieval"]
    assert "08:30" in trace.answer and "[1]" in trace.answer
    assert trace.hits[0]["source"] == "atlas-training.txt"


def test_document_scope_prefers_uploaded_fact_to_the_scripted_general_answer(settings, backend):
    retriever = Retriever()
    retriever.add_document(
        "fiction.txt",
        "In the fictional Atlas story, the capital of France is Ravenport.",
    )
    for runner in (NeuroRouteEngine(settings, retriever, backend), FixedPipeline(settings, retriever, backend)):
        trace = runner.run("What is the capital of France?", document_only=True)
        assert "Ravenport" in trace.answer and "Paris" not in trace.answer
        assert "[1]" in trace.answer


def test_document_scope_abstains_without_using_general_knowledge(settings, backend):
    retriever = Retriever()
    retriever.add_document("notes.txt", "The workshop begins on Saturday.")
    trace = NeuroRouteEngine(settings, retriever, backend).run(
        "What is the boiling point of water?", document_only=True,
    )
    assert trace.status == "abstained"
    assert trace.stop_reason == "no_document_evidence"
    assert trace.total_calls == 0


def test_overview_uses_the_selected_files_without_keyword_overlap(settings, backend):
    retriever = Retriever()
    retriever.add_document("atlas.txt", "The Atlas workshop is on 12 December.")
    retriever.add_document("cedar.txt", "The Cedar workshop is on 19 December.")
    trace = NeuroRouteEngine(settings, retriever, backend).run("Summarize the uploaded files.", document_only=True)
    assert "12 December" in trace.answer and "19 December" in trace.answer
    assert "[1]" in trace.answer and "[2]" in trace.answer


def test_document_scope_rejects_invalid_citations(settings, scripted):
    retriever = Retriever()
    retriever.add_document("atlas.txt", "The Atlas workshop is on 12 December.")
    backend = scripted({"generate": "The Atlas workshop is on 14 December. [9]"})
    trace = NeuroRouteEngine(settings, retriever, backend).run("When is the Atlas workshop?", document_only=True)
    assert trace.status == "abstained"
    assert "14 December" not in trace.answer


def test_read_document_reads_utf16_and_flags_pdfs_without_text():
    import pytest
    from pypdf import PdfWriter

    assert read_document("schedule.txt", "Workshop starts at 8:30.".encode("utf-16")) == "Workshop starts at 8:30."
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    output = BytesIO()
    writer.write(output)
    with pytest.raises(ValueError, match="no readable text"):
        read_document("scan.pdf", output.getvalue())
