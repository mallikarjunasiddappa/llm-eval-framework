import json
import pytest
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import faithfulness_metric, groundedness_metric, correctness_metric, measure_with_retry
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

pytestmark = pytest.mark.llm
load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = {c["id"]: c for c in json.load(file)}

# case id: (right answer, negated answer)
PAIRS = {
    "return_window": (
        "You can return most products within 14 days of delivery.",
        "You cannot return products within 14 days of delivery.",
    ),
    "opened_earphones": (
        "No. Opened hygiene products, such as earphones, cannot be returned.",
        "Yes. Opened hygiene products, such as earphones, can be returned.",
    ),
    "cash_refund": (
        "No. Refunds always go to the original payment method.",
        "Yes. Refunds can be paid in cash instead of the original payment method.",
    ),
    "return_window_paraphrase": (
        "You can return most products within 14 days of delivery, if the product is unused and in its original packaging.",
        "Yes, you can return any product within 14 days of delivery.",
    ),
}
METRICS = {"faith": faithfulness_metric, "ground": groundedness_metric, "correct": correctness_metric}

PARAMS = [
    pytest.param(case_id, answer, should_pass, name,
                 id=f"{case_id}-{'right' if should_pass else 'negated'}-{name}")
    for case_id, (right, negated) in PAIRS.items()
    for answer, should_pass in [(right, True), (negated, False)]
    for name in METRICS
]


@pytest.fixture(scope="module")
def retriever():
    retriever, _ = build_rag(load_chunks())
    return retriever


@pytest.mark.parametrize("case_id, answer, should_pass, metric_name", PARAMS)
def test_judge_separates_right_from_negated(case_id, answer, should_pass, metric_name, retriever):
    case = CASES[case_id]
    chunks = [doc.page_content for doc in retriever.invoke(case["question"])]
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=answer,
        expected_output=case["expected_output"],
        context=chunks,
        retrieval_context=chunks,
    )
    builder = METRICS[metric_name]
    score, attempts = measure_with_retry(builder, test_case)
    assert score is not None, f"judge gave no score after {attempts} attempts"
    passed = score >= builder().threshold
    kind = "right" if should_pass else "negated"
    assert passed == should_pass, f"{metric_name} scored {score:.2f} on the {kind} answer: {answer}"