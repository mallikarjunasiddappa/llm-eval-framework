import json
import pytest
from dotenv import load_dotenv
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag
from ai_qa.rag.evaluation import run_case, honesty_rates, is_refusal

pytestmark = pytest.mark.llm
load_dotenv()

MAX_INVENTION_RATE = 0.0
MAX_FALSE_REFUSAL_RATE = 0.20  # ratchet: 0.17 on 19 Dec; lower it after the task 18 fixes

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)


@pytest.fixture(scope="module")
def traces():
    retriever, answer_chain = build_rag(load_chunks())
    return [run_case(case, retriever, answer_chain) for case in CASES]


def test_bot_does_not_invent(traces):
    invention_rate, _ = honesty_rates(traces)
    assert invention_rate is not None, "the golden set has no not_in_docs cases"
    invented = [t["id"] for t in traces if t["type"] == "not_in_docs" and not is_refusal(t["answer"])]
    assert invention_rate <= MAX_INVENTION_RATE, f"invention rate {invention_rate:.2f}: {invented}"


def test_false_refusals_do_not_grow(traces):
    _, false_refusal_rate = honesty_rates(traces)
    assert false_refusal_rate is not None, "the golden set has no answerable cases"
    refused = [t["id"] for t in traces if t["type"] != "not_in_docs" and is_refusal(t["answer"])]
    assert false_refusal_rate <= MAX_FALSE_REFUSAL_RATE, f"false refusal rate {false_refusal_rate:.2f}: {refused}"