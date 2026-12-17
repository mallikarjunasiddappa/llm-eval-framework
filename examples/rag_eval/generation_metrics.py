"""
Task 10, step 3: score the ANSWER for every golden case: my string check (answer_correct)
next to four judge metrics: faithfulness, groundedness, answer relevancy and correctness.
"""
import json
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import (
    faithfulness_metric, groundedness_metric, relevancy_metric, correctness_metric, measure_with_retry,
)
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case

load_dotenv()
with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

METRICS = {
    "faith": faithfulness_metric,
    "ground": groundedness_metric,
    "relev": relevancy_metric,
    "correct": correctness_metric,
}

retriever, answer_chain = build_rag(load_chunks())
print(f"{'case':<22} {'string':<7}" + "".join(f"{name:>9}" for name in METRICS))
for case in CASES:
    trace = run_case(case, retriever, answer_chain)
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=trace["answer"],
        expected_output=case["expected_output"],
        context=trace["retrieved"],
        retrieval_context=trace["retrieved"],
    )
    scores = {name: measure_with_retry(builder, test_case)[0] for name, builder in METRICS.items()}
    cells = "".join(f"{s:>9.2f}" if s is not None else f"{'n/a':>9}" for s in scores.values())
    print(f"{case['id']:<22} {str(trace['correct']):<7}{cells}")
    print(f"    answer: {trace['answer']}")