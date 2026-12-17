"""
Task 9, step 4b: score retrieval for every golden case with five numbers side by side:
hit and reciprocal rank (deterministic, free) and DeepEval's contextual recall, precision
and relevancy (LLM judge, paid). Out-of-scope cases are skipped: there is nothing to retrieve.
"""
import json

from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from ai_qa.judge import (
    contextual_precision_metric,
    contextual_recall_metric,
    contextual_relevancy_metric,
    measure_with_retry,
)
from ai_qa.rag.evaluation import reciprocal_rank, run_case
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = [case for case in json.load(file) if case["type"] != "not_in_docs"]

METRICS = {
    "recall": contextual_recall_metric,
    "precision": contextual_precision_metric,
    "relevancy": contextual_relevancy_metric,
}

retriever, answer_chain = build_rag(load_chunks())

print(f"{'case':<22} {'hit':<6} {'RR':<5} {'recall':<7} {'precision':<10} relevancy")
rows = []
for case in CASES:
    trace = run_case(case, retriever, answer_chain)
    test_case = LLMTestCase(
        input=case["question"],
        actual_output=trace["answer"],
        expected_output=case["expected_output"],
        retrieval_context=trace["retrieved"],
    )
    scores = {name: measure_with_retry(builder, test_case)[0] for name, builder in METRICS.items()}
    rr = reciprocal_rank(trace["retrieved"], case["expected_chunk"])
    rows.append({"hit": trace["hit"], "rr": rr})
    print(f"{case['id']:<22} {str(trace['hit']):<6} {rr:<5.2f} {scores['recall']:<7.2f} "
          f"{scores['precision']:<10.2f} {scores['relevancy']:.2f}")

hit_rate = sum(row["hit"] for row in rows) / len(rows)
mrr = sum(row["rr"] for row in rows) / len(rows)
print(f"\nhit rate @3: {hit_rate:.2f}   MRR: {mrr:.2f}   ({len(rows)} cases, out-of-scope skipped)")