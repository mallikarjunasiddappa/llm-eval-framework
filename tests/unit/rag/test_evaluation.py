import pytest

from ai_qa.rag.evaluation import answer_correct, classify, retrieval_hit

RETRIEVED = ["3. Refunds\n| Gift card | A new gift card is sent by email within 1 working day |",
             "Q: Can I get my money back in cash?\nA: No."]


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