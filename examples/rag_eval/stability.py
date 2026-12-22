"""
Task 18, step 1: how stable is each case across the last N saved runs?
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path("runs").glob("run_*.json"))[-N:]]

passes = defaultdict(int)
seen = defaultdict(int)
for run in runs:
    for r in run["results"]:
        seen[r["id"]] += 1
        passes[r["id"]] += r["result"] == "pass"

setups = sorted({f"{run.get('model')} / prompt {run.get('prompt_sha')} / k {run.get('top_k')}" for run in runs})
print(f"last {len(runs)} runs, setups: {setups}")
if len(setups) > 1:
    print("  WARNING: these runs used different models or prompts, so flakiness here is not noise") 

for case_id, count in sorted(passes.items(), key=lambda item: item[1]):
    if count < seen[case_id]:
        label = "ALWAYS FAILS" if count == 0 else "FLAKY"
        print(f"  {label:<13} {case_id}: passed {count}/{seen[case_id]}")
print(f"stable passes: {sum(passes[c] == seen[c] for c in passes)}/{len(passes)}")