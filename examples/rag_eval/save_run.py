"""
Task 14: run the golden set once and save the results + metadata as a JSON file in runs/.
"""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.pipeline import RAG_INSTRUCTIONS
from ai_qa.rag.system import build_rag, TOP_K
from ai_qa.rag.evaluation import run_case
from langchain_openai import ChatOpenAI
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT
from ai_qa.rag.embeddings import EMBED_MODEL


load_dotenv()
with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

retriever, answer_chain = build_rag(load_chunks())
results = []
for case in CASES:
    trace = run_case(case, retriever, answer_chain)
    results.append({key: trace[key] for key in ("id", "type", "hit", "correct", "result", "answer")})

run = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "prompt_sha": hashlib.sha256(RAG_INSTRUCTIONS.encode()).hexdigest()[:12],
    "model": DEFAULT_MODEL,
    "served_model": ChatOpenAI(model=DEFAULT_MODEL).invoke("Say OK").response_metadata.get("model_name"),
    "embed_model": EMBED_MODEL,
    "reasoning_effort": REASONING_EFFORT,
    "top_k": TOP_K,
    "cases": len(CASES),
    "passed": sum(r["result"] == "pass" for r in results),
    "results": results,
}

Path("runs").mkdir(exist_ok=True)
path = Path("runs") / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"saved {path}: {run['passed']}/{run['cases']} passed, commit {run['git_commit']}, prompt {run['prompt_sha']}")