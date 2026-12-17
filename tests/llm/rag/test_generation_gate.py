import json
import warnings
import pytest
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import groundedness_metric, correctness_metric, measure_with_retry
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case

pytestmark = pytest.mark.llm
load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

GATE_METRICS = {"ground": groundedness_metric, "correct": correctness_metric}


@pytest.fixture(scope="module")
def traces():
    retriever, answer_chain = build_rag(load_chunks())
    return {case["id"]: run_case(case, retriever, answer_chain) for case in CASES}


@pytest.mark.parametrize("metric_name", GATE_METRICS)
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_generation_gate(case, metric_name, traces):
    trace = traces[case["id"]]
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=trace["answer"],
        expected_output=case["expected_output"],
        context=trace["retrieved"],
        retrieval_context=trace["retrieved"],
    )
    builder = GATE_METRICS[metric_name]
    threshold = builder().threshold
    label = f"{case['id']} {metric_name}"

    first, attempts = measure_with_retry(builder, test_case)
    assert first is not None, f"{label}: judge gave no score after {attempts} attempts"
    score = first
    if first < threshold:
        score, attempts = measure_with_retry(builder, test_case)
        assert score is not None, f"{label}: judge gave no score on confirm after {attempts} attempts"
        if score >= threshold:
            warnings.warn(f"{label}: judge flake, {first:.2f} then {score:.2f}")
    assert score >= threshold, (
        f"{label}: {first:.2f}, confirmed {score:.2f} < {threshold}; answer: {trace['answer']}"
    )