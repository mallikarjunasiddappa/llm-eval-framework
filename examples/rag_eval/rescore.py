"""
Task 18, step 3c: re-score saved answers with today's metric. No API calls.
"""
import json
from collections import defaultdict
from pathlib import Path

from ai_qa.rag.evaluation import classify, score_answer

CASES = {c["id"]: c for c in json.loads(Path("data/rag_eval_set.json").read_text(encoding="utf-8"))}

groups = defaultdict(list)
for path in sorted(Path("runs").glob("run_*.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("model") == "gpt-6-luna":
        groups[(run["prompt_sha"], run.get("top_k"))].append(run)
for prompt, runs in groups.items():
    passes = defaultdict(int)
    counts = []
    for run in runs:
        passed = 0
        for r in run["results"]:
            ok = classify(r["hit"], score_answer(CASES[r["id"]], r["answer"])) == "pass"
            passes[r["id"]] += ok
            passed += ok
        counts.append(passed)
    stable = sum(p == len(runs) for p in passes.values())
    print(f"prompt {prompt}: {len(runs)} runs, pass counts {counts}, stable {stable}/{len(passes)}")
    for case_id, p in sorted(passes.items()):
        if p < len(runs):
            print(f"    {case_id}: {p}/{len(runs)}")