import json

import pytest

from ai_qa.rag.filters import is_current
from ai_qa.rag.loading import load_chunks

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)
    

KNOWN_TYPES = {"normal", "paraphrase", "version_conflict", "multi_source", "not_in_docs"}
CURRENT_TEXTS = [chunk.page_content for chunk in load_chunks() if is_current(chunk)]


def test_ids_are_unique():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids)), f"duplicate ids: {ids}"


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case_is_well_formed(case):
    assert case["type"] in KNOWN_TYPES, f"unknown type {case['type']!r}"
    assert case["question"].strip(), "empty question"
    assert case["expected_any"], "expected_any is empty"
    assert case["expected_output"].strip(), "expected_output is empty"
    output = case["expected_output"].lower()
    assert any(phrase.lower() in output for phrase in case["expected_any"]), (
        f"no expected_any phrase {case['expected_any']} in expected_output {case['expected_output']!r}"
    )
    if case["type"] == "not_in_docs":
        assert case["expected_chunk"] == [], "not_in_docs must have no expected_chunk"
    else:
        assert case["expected_chunk"], "expected_chunk is empty"


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_expected_chunks_exist_in_current_documents(case):
    for expected in case["expected_chunk"]:
        found = any(expected in text for text in CURRENT_TEXTS)
        assert found, f"{expected!r} is not in any current chunk"