import pytest
from langchain_core.documents import Document

from ai_qa.rag.evaluation import answer_correct, classify, reciprocal_rank, retrieval_hit, run_case

RETRIEVED = ["3. Refunds\n| Gift card | A new gift card is sent by email within 1 working day |",
             "Q: Can I get my money back in cash?\nA: No."]

class FakeRetriever:
    def __init__(self, texts):
        self.texts = texts

    def invoke(self, question):
        return [Document(page_content=text) for text in self.texts]


class FakeChain:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, question):
        return self.answer


def test_hit_when_expected_text_is_in_a_retrieved_chunk():
    assert retrieval_hit(RETRIEVED, ["A new gift card is sent"]) is True


def test_miss_when_expected_text_is_in_no_retrieved_chunk():
    assert retrieval_hit(RETRIEVED, ["within 14 days of delivery"]) is False


def test_hit_is_none_when_nothing_should_be_retrieved():
    assert retrieval_hit(RETRIEVED, []) is None


def test_answer_correct_ignores_case():
    assert answer_correct("It takes ONE WORKING DAY.", ["one working day"]) is True


def test_answer_wrong_when_no_expected_phrase():
    assert answer_correct("I don't know.", ["1 working day", "one working day"]) is False

def test_11_working_days_does_not_match_1_working_day():
    assert answer_correct("Gift card refunds take 11 working days.", ["1 working day", "one working day"]) is False


@pytest.mark.parametrize("hit, correct, expected", [
    (True, True, "pass"),
    (True, False, "generation_failure"),
    (False, True, "correct_by_luck"),
    (False, False, "retrieval_failure"),
    (None, True, "pass"),
    (None, False, "invented_answer"),
])
def test_classify(hit, correct, expected):
    assert classify(hit, correct) == expected

def test_run_case_reports_generation_failure_when_right_chunk_but_wrong_answer():
    # 1. the test case (like one entry in rag_eval_set.json)
    case = {
        "id": "gift_card_refund",
        "type": "normal",
        "question": "I paid with a gift card. How long does my refund take?",
        "expected_any": ["1 working day", "one working day"],
        "expected_chunk": ["A new gift card is sent"],
    }

    # 2. fakes: the retriever finds the right chunk, the model refuses anyway
    retriever = FakeRetriever(["3. Refunds\n| Gift card | A new gift card is sent by email within 1 working day |"])
    chain = FakeChain("I don't know.")

    # 3. run the case
    trace = run_case(case, retriever, chain)

    # 4. check the trace
    assert trace["hit"] is True
    assert trace["correct"] is False
    assert trace["result"] == "generation_failure"

def test_rr_is_1_when_first_chunk_is_correct():
    assert reciprocal_rank(RETRIEVED, ["A new gift card is sent"]) == 1.0


def test_rr_is_half_when_second_chunk_is_correct():
    assert reciprocal_rank(RETRIEVED, ["Can I get my money back in cash?"]) == 0.5


def test_rr_is_0_when_no_chunk_is_correct():
    assert reciprocal_rank(RETRIEVED, ["within 14 days of delivery"]) == 0.0


def test_rr_is_none_when_nothing_to_find():
    assert reciprocal_rank(RETRIEVED, []) is None
    

def test_answer_with_phrase_is_correct():
    assert answer_correct("You can return most products within 14 days of delivery.", ["14 days"]) is True


@pytest.mark.xfail(
    strict=True,
    reason="Known limitation: the string check ignores negation, so 'cannot … 14 days' still matches. "
           "LLM judges must catch this (task 10, step 6b).",
)
def test_negated_answer_is_not_correct():
    assert answer_correct("You cannot return products within 14 days of delivery.", ["14 days"]) is False

def test_curly_apostrophe_matches_expected_phrase():
    assert answer_correct("I don’t know.", ["I don't know"])


def test_not_in_docs_case_passes_on_any_refusal_wording():
    case = {"id": "cancel_order", "type": "not_in_docs", "question": "Can I cancel?",
            "expected_chunk": [], "expected_any": ["I don't know"]}
    trace = run_case(case, FakeRetriever([]), FakeChain("Our policy does not cover cancelling an order."))
    assert trace["result"] == "pass"