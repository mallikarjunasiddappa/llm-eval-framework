"""
Task 17, step 6: run the citation prompt on the golden set (free checks only).
"""
import json
from collections import Counter

from dotenv import load_dotenv
from ai_qa.rag.citations import CITE_TEMPLATE, citation_checks, extract_citations
from ai_qa.rag.evaluation import run_case, is_refusal
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

retriever, answer_chain = build_rag(load_chunks(), template=CITE_TEMPLATE)


def label(checks, refused):
    if refused:
        return "refusal_ok" if not checks["present"] else "refusal_with_citation"
    if not checks["present"]:
        return "missing"
    if not checks["valid"]:
        return "invalid"
    if not checks["correct"]:
        return "wrong_source"
    return "ok"

labels = Counter()
for case in CASES:
    trace = run_case(case, retriever, answer_chain)
    checks = citation_checks(trace["answer"], trace["retrieved"], case["expected_chunk"])
    result = label(checks, is_refusal(trace["answer"]))
    labels[result] += 1
    print(f"{case['id']:<26} {result:<22} {extract_citations(trace['answer'])}")

print("\nSummary:", dict(labels))