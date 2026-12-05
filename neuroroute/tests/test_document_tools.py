import re

import pytest

from neuroroute.engine import NeuroRouteEngine
from neuroroute.evaluation import Question, grade, load_questions
from neuroroute.retrieval import Retriever


@pytest.mark.parametrize(('question_id', 'expected'), [
    ('q32', '₹49,990 per year'),
    ('q33', '₹15 in overage charges'),
    ('q34', '₹1,249.75'),
    ('q35', 'HTTP 429 with a Retry-After header'),
    ('q36', 'No. 10 days exceeds the 7-day'),
    ('q37', '50 GB of extra storage'),
])
def test_document_reasoning_returns_a_cited_local_answer(settings, retriever, backend, question_id, expected):
    question = next(q for q in load_questions() if q.id == question_id)
    trace = NeuroRouteEngine(settings, retriever, backend).run(question.question)

    assert expected in trace.answer
    assert grade(question, trace.answer)
    assert trace.status == 'answered' and trace.stop_reason == 'document_tool'
    assert trace.total_calls == 0 and trace.plan['max_calls'] == 0
    assert [step.kind for step in trace.steps] == ['estimate', 'retrieve', 'calculator']
    citations = [int(number) for number in re.findall(r'\[(\d+)\]', trace.answer)]
    assert citations and all(1 <= number <= len(trace.hits) for number in citations)


def test_storage_uses_the_uploaded_price_and_cites_the_upload(settings, backend):
    retriever = Retriever()
    retriever.add_document('storage.txt', 'Additional storage costs ₹12 per GB per month.')
    trace = NeuroRouteEngine(settings, retriever, backend).run(
        'How many GB of extra storage can ₹300 per month buy?', document_only=True,
    )

    assert '25 GB of extra storage. [1]' in trace.answer
    assert trace.total_calls == 0
    assert trace.hits[0]['source'] == 'storage.txt'


def test_conflicting_prices_fall_back_to_the_model(settings, scripted):
    retriever = Retriever()
    retriever.add_document('storage-a.txt', 'Extra storage costs ₹12 per GB per month.')
    retriever.add_document('storage-b.txt', 'Extra storage costs ₹15 per GB per month.')
    backend = scripted({'generate': 'The files give two different prices for extra storage. [1] [2]'})
    trace = NeuroRouteEngine(settings, retriever, backend).run(
        'How many GB of extra storage can ₹300 per month buy?', document_only=True,
    )

    assert trace.total_calls > 0
    assert 'two different prices' in trace.answer
    assert all(step.kind != 'calculator' for step in trace.steps)


def test_numeric_grades_ignore_citation_numbers():
    question = Question('example', 'doc', 'test', 'answer', 'How many attempts?', ['3'])
    assert not grade(question, 'The document describes retry attempts. [3]')
    assert grade(question, 'The policy allows 3 attempts. [1]')
