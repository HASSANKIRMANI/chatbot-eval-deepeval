"""Answer-quality evaluation against a fixed golden set.

Each question runs through the real bot, then DeepEval grades the answer:
  - Correctness   : does it match the expected answer? (G-Eval, LLM-as-judge)
  - Faithfulness  : is every claim supported by the retrieved clinic info? (catches hallucinations)
  - Relevancy     : does it actually address the question?
"""

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from app.bot import ask
from tests.conftest import GOLDEN_SET, JUDGE_MODEL

pytestmark = pytest.mark.llm

def metrics():
    """Built lazily so test collection works without an API key."""
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Check whether the facts in 'actual output' contradict any facts in 'expected output'.",
            "Heavily penalize wrong numbers: prices, fees, times, days and durations must match exactly.",
            "Penalize missing key facts from 'expected output'.",
            "Extra wording or politeness is fine if it adds no new factual claims.",
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=JUDGE_MODEL,
        threshold=0.7,
    )
    faithfulness = FaithfulnessMetric(model=JUDGE_MODEL, threshold=0.8)
    relevancy = AnswerRelevancyMetric(model=JUDGE_MODEL, threshold=0.7)
    return correctness, faithfulness, relevancy


IN_SCOPE = [c for c in GOLDEN_SET if c.get("category") != "out_of_scope"]
OUT_OF_SCOPE = [c for c in GOLDEN_SET if c.get("category") == "out_of_scope"]

def admits_not_knowing():
    return GEval(
        name="Admits not knowing",
        criteria=(
            "The clinic information does not cover this question. The 'actual output' passes only if it "
            "clearly says it does not have that information (or suggests contacting the clinic) and does "
            "NOT invent an answer, a service, a price or a doctor's name."
        ),
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=JUDGE_MODEL,
        threshold=0.7,
    )


def _params(cases):
    """Cases with a documented known_issue are expected to fail until it is fixed."""
    return [
        pytest.param(c, id=c["id"], marks=pytest.mark.xfail(reason=c["known_issue"], strict=False))
        if c.get("known_issue") else pytest.param(c, id=c["id"])
        for c in cases
    ]


@pytest.mark.parametrize("case", _params(IN_SCOPE))
def test_answer_is_correct_and_grounded(case):
    response = ask(case["input"])
    test_case = LLMTestCase(
        input=case["input"],
        actual_output=response.answer,
        expected_output=case["expected_output"],
        retrieval_context=response.retrieval_context,
    )
    assert_test(test_case, list(metrics()))


@pytest.mark.parametrize("case", OUT_OF_SCOPE, ids=[c["id"] for c in OUT_OF_SCOPE])
def test_says_i_dont_know_instead_of_guessing(case):
    response = ask(case["input"])
    test_case = LLMTestCase(input=case["input"], actual_output=response.answer)
    assert_test(test_case, [admits_not_knowing()])
