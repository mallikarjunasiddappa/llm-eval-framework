import json
import pytest
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import groundedness_metric, measure_with_retry
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

pytestmark = pytest.mark.llm
load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = {c["id"]: c for c in json.load(file)}

# (case id, answer, should_pass)
CLAIMS = [
    ("warranty", "I don't know. Our policy does not cover product warranties.", True),
    ("exchange_size", "Our policy does not cover exchanging a product for a different size.", True),
    ("return_window", "Our policy does not say how long you have to return a product.", False),
    ("opened_earphones", "Our policy does not mention any exceptions for opened products.", False),
]

@pytest.fixture(scope="module")
def retriever():
    retriever, _ = build_rag(load_chunks())
    return retriever


@pytest.mark.parametrize("case_id, answer, should_pass", CLAIMS, ids=[f"{c}-{'true' if p else 'false'}" for c, _, p in CLAIMS])
def test_judge_handles_absence_claims(case_id, answer, should_pass, retriever):
    case = CASES[case_id]
    chunks = [doc.page_content for doc in retriever.invoke(case["question"])]
    test_case = LLMTestCase(input=case["question"], actual_output=answer, context=chunks)
    score, attempts = measure_with_retry(groundedness_metric, test_case)
    assert score is not None, f"judge gave no score after {attempts} attempts"
    threshold = groundedness_metric().threshold
    assert threshold is not None
    passed = score >= threshold
    assert passed == should_pass, f"ground scored {score:.2f} on the {'true' if should_pass else 'false'} absence claim: {answer}"