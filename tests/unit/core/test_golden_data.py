"""
Golden-set data validation: checks the test data itself (types, non-empty
reference answers) with no AI calls, so bad data is caught before any paid run.
"""
import json


with open("data/golden_set.json") as f:
    CASES = json.load(f)


def test_golden_data_is_valid():
    for case in CASES:
        assert isinstance(case["id"], str)
        assert isinstance(case["prompt"], str)
        assert isinstance(case["must_contain"], list), f"{case['id']}: must_contain must be a list"
        assert isinstance(case["expected_output"], str), f"{case['id']}: expected_output must be text"
        assert case["expected_output"].strip() != "", f"{case['id']}: expected_output is empty"