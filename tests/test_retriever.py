"""Offline tests for the retrieval step. No API key needed, so they run on every push.

If retrieval returns the wrong section, the LLM can't answer correctly,
so this is the cheapest place to catch a regression.
"""

import pytest

from app.retriever import load_sections, retrieve

EXPECTED_SECTION = {
    "What time do you open on Saturday?": "Opening hours",
    "Is there a fee if I cancel my appointment the same morning?": "Cancellations",
    "How long does a prescription refill take?": "Prescription refills",
    "When will my blood test results be ready?": "Lab results",
    "How much is a visit without insurance?": "Insurance and payment",
    "How do I get a copy of my medical records?": "Medical records",
    "I have chest pain, what should I do?": "Emergencies",
    "How can I book an appointment?": "Booking appointments",
}


def test_knowledge_base_has_all_sections():
    titles = {s.title for s in load_sections()}
    assert set(EXPECTED_SECTION.values()) <= titles


@pytest.mark.parametrize("question,section", EXPECTED_SECTION.items())
def test_top_result_is_the_right_section(question, section):
    results = retrieve(question, k=2)
    assert results, f"nothing retrieved for: {question}"
    assert results[0].startswith(section), f"expected '{section}', got '{results[0][:40]}'"


def test_unrelated_question_retrieves_little():
    assert len(retrieve("What is the capital of France?")) <= 1


@pytest.mark.xfail(reason="Known issue: weekday names are not mapped to 'Monday to Friday'", strict=True)
def test_weekday_name_finds_opening_hours():
    assert retrieve("Until what time can I come in on a Wednesday?")[0].startswith("Opening hours")
