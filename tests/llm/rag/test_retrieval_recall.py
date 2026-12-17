import json
import warnings
import pytest
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import contextual_recall_metric, measure_with_retry, CONTEXT_RECALL_THRESHOLD
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case

pytestmark = pytest.mark.llm

load_dotenv()
with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = [c for c in json.load(file) if c["type"] != "not_in_docs"]


@pytest.fixture(scope="module")
def rag():
    return build_rag(load_chunks())


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_retrieval_recall(case, rag):
    retriever, answer_chain = rag
    trace = run_case(case, retriever, answer_chain)
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=trace["answer"],
        expected_output=case["expected_output"],
        retrieval_context=trace["retrieved"],
    )

    first, attempts = measure_with_retry(contextual_recall_metric, test_case)
    assert first is not None, f"{case['id']}: judge gave no score after {attempts} attempts"
    score = first
    if first < CONTEXT_RECALL_THRESHOLD:
        score, attempts = measure_with_retry(contextual_recall_metric, test_case)
        assert score is not None, f"{case['id']}: judge gave no score on confirm after {attempts} attempts"
        if score >= CONTEXT_RECALL_THRESHOLD:
            warnings.warn(f"{case['id']}: judge flake, recall {first:.2f} then {score:.2f}")
    assert score >= CONTEXT_RECALL_THRESHOLD, (
        f"{case['id']}: recall {first:.2f}, confirmed {score:.2f} < {CONTEXT_RECALL_THRESHOLD}"
    )