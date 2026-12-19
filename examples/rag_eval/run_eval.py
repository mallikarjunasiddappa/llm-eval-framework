"""
Task 8, step 5: run the RAG eval set through the real system and print a report.
"""
import json
from collections import Counter

from dotenv import load_dotenv
from ai_qa.rag.evaluation import run_case, honesty_rates
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

retriever, answer_chain = build_rag(load_chunks())

traces = [run_case(case, retriever, answer_chain) for case in CASES]

for trace in traces:
    print(f"{trace['id']:<22} {trace['type']:<17} hit={str(trace['hit']):<5} "
          f"correct={str(trace['correct']):<5} {trace['result']}")

print("\nSummary:", dict(Counter(trace["result"] for trace in traces)))
passed = sum(trace["result"] == "pass" for trace in traces)
print(f"Pass rate: {passed}/{len(traces)}")
invention_rate, false_refusal_rate = honesty_rates(traces)
print(f"Invention rate: {invention_rate:.2f}   False refusal rate: {false_refusal_rate:.2f}")

for trace in traces:
    if trace["result"] != "pass":
        print(f"\n--- {trace['id']}: {trace['result']} ---")
        print("Q:", trace["question"])
        print("A:", trace["answer"])
        for number, text in enumerate(trace["retrieved"], start=1):
            print(f"  {number}. {text.splitlines()[0][:70]}")