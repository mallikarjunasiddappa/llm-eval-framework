"""
Task 20: tokens, cost and time per answer over the golden set.
"""
import json
import statistics
import time

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT
from ai_qa.rag.evaluation import format_docs
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import TEMPLATE, TOP_K, build_rag

load_dotenv()
PRICE_IN, PRICE_OUT = 0.10 / 1_000_000, 0.50 / 1_000_000   # gpt-6-luna, USD per token

retriever, _ = build_rag(load_chunks())
model = TEMPLATE | ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT)

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    cases = json.load(file)

rows = []
for case in cases:
    t0 = time.perf_counter()
    docs = retriever.invoke(case["question"])
    t1 = time.perf_counter()
    message = model.invoke({"context": format_docs(docs), "question": case["question"]})
    t2 = time.perf_counter()
    usage = message.usage_metadata
    rows.append((t1 - t0, t2 - t1, usage["input_tokens"], usage["output_tokens"]))

retrieve, generate, tokens_in, tokens_out = zip(*rows)
cost = [i * PRICE_IN + o * PRICE_OUT for i, o in zip(tokens_in, tokens_out)]
p95 = lambda values: statistics.quantiles(values, n=20)[-1]
print(f"k={TOP_K}, {len(rows)} answers")
print(f"input tokens   avg {statistics.mean(tokens_in):6.0f}")
print(f"output tokens  avg {statistics.mean(tokens_out):6.0f}")
print(f"retrieval s    p50 {statistics.median(retrieve):.2f}  p95 {p95(retrieve):.2f}")
print(f"generation s   p50 {statistics.median(generate):.2f}  p95 {p95(generate):.2f}")
print(f"cost per 1,000 answers: ${statistics.mean(cost) * 1000:.3f}")