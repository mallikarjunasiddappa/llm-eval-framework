"""
Golden-set LLM test: asks the AI every golden prompt and checks the answer
contains the required words. Data validation lives in tests/unit/test_golden_data.py.
"""

import json
import pytest
from ai_qa.llm import ask


with open("data/golden_set.json") as f:
    CASES = json.load(f)

CASE_IDS = []
for case in CASES:
    CASE_IDS.append(case["id"])


@pytest.mark.llm
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_golden_case(case):
    answer = ask(case["prompt"])
    for word in case["must_contain"]:
        assert word in answer.lower()
