import json
import sys
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import (
    contextual_recall_metric, contextual_precision_metric, contextual_relevancy_metric,
    faithfulness_metric, groundedness_metric, relevancy_metric, correctness_metric,
)
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case

BUILDERS = {
    "recall": contextual_recall_metric, "precision": contextual_precision_metric,
    "relevancy": contextual_relevancy_metric, "faith": faithfulness_metric,
    "ground": groundedness_metric, "relev": relevancy_metric, "correct": correctness_metric,
}

load_dotenv()
case_id, names = sys.argv[1], sys.argv[2:]
with open("data/rag_eval_set.json", encoding="utf-8") as file:
    case = next(c for c in json.load(file) if c["id"] == case_id)

retriever, answer_chain = build_rag(load_chunks())
trace = run_case(case, retriever, answer_chain)

for rank, text in enumerate(trace["retrieved"], start=1):
    print(f"--- chunk {rank} ---\n{text}\n")
print("answer:", trace["answer"])

test_case = LLMTestCase(
    input=case["question"],
    actual_output=trace["answer"],
    expected_output=case["expected_output"],
    context=trace["retrieved"],
    retrieval_context=trace["retrieved"],
)
for name in names:
    for attempt in range(1, 4):
        metric = BUILDERS[name]()
        try:
            metric.measure(test_case)
            break
        except Exception as error:
            print(f"\n{name}: judge error on attempt {attempt}: {type(error).__name__}")
    else:
        print(f"\n{name}: no score after 3 attempts")
        continue
    print(f"\n{name}: {metric.score:.2f}\nreason: {metric.reason}")