"""
Task 14: compare two saved runs (default: the last two in runs/) and print a regression report.
Exit code 1 if any case regressed, so CI can use it.
"""
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


if len(sys.argv) == 3:
    old_path, new_path = sys.argv[1], sys.argv[2]
else:
    runs = sorted(Path("runs").glob("run_*.json"))
    if len(runs) < 2:
        sys.exit("need at least two runs in runs/")
    old_path, new_path = runs[-2], runs[-1]
old, new = load(old_path), load(new_path)

print(f"old: {old_path}  {old['passed']}/{old['cases']}  commit {old['git_commit']}  prompt {old['prompt_sha']}")
print(f"new: {new_path}  {new['passed']}/{new['cases']}  commit {new['git_commit']}  prompt {new['prompt_sha']}")
for key in ("git_commit", "prompt_sha", "cases", "model", "served_model", "embed_model", "reasoning_effort", "top_k"):
    if old.get(key) != new.get(key):
        print(f"  CHANGED {key}: {old.get(key)} -> {new.get(key)}")

old_by_id = {r["id"]: r for r in old["results"]}
new_by_id = {r["id"]: r for r in new["results"]}
regressed = 0
unchanged = 0
for case_id, now in new_by_id.items():
    before = old_by_id.get(case_id)
    if before is None:
        print(f"  NEW CASE  {case_id}: {now['result']}")
    elif before["result"] == now["result"]:
        unchanged += 1
    else:
        label = "FIXED" if now["result"] == "pass" else "REGRESSED"
        regressed += label == "REGRESSED"
        print(f"  {label:<9} {case_id}: {before['result']} -> {now['result']}")
        print(f"      answer now: {now['answer']}")
for case_id in old_by_id.keys() - new_by_id.keys():
    print(f"  REMOVED   {case_id}")

print(f"unchanged: {unchanged}, regressed: {regressed}")
sys.exit(1 if regressed else 0)