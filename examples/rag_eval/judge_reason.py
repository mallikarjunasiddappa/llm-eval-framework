import json
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from ai_qa.judge import contextual_recall_metric, contextual_precision_metric
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case

load_dotenv()
with open("data/rag_eval_set.json", encoding="utf-8") as file:
        case = next(c for c in json.load(file) if c["id"] == "opened_earphones")

retriever, answer_chain = build_rag(load_chunks())
trace = run_case(case, retriever, answer_chain)

for rank, text in enumerate(trace["retrieved"], start=1):
    print(f"--- chunk {rank} ---\n{text}\n")
print("answer:", trace["answer"])

test_case = LLMTestCase(
    input=case["question"],
    actual_output=trace["answer"],
    expected_output=case["expected_output"],
    retrieval_context=trace["retrieved"],
)
for name, builder in {"recall": contextual_recall_metric, "precision": contextual_precision_metric}.items():
    metric = builder()
    metric.measure(test_case)
    print(f"\n{name}: {metric.score:.2f}\nreason: {metric.reason}")