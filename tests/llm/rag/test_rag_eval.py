import json

import pytest
from dotenv import load_dotenv

from ai_qa.rag.evaluation import run_case
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)


@pytest.fixture(scope="module")
def rag():
    return build_rag(load_chunks())


@pytest.mark.llm
@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_rag_case_passes(rag, case):
    retriever, answer_chain = rag
    trace = run_case(case, retriever, answer_chain)
    assert trace["result"] == "pass", (
        f"{trace['result']}: answer={trace['answer']!r}, "
        f"retrieved={[text.splitlines()[0] for text in trace['retrieved']]}"
    )