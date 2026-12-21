from ai_qa.rag.citations import citation_checks

RETRIEVED = [
    "1. Right to return\nYou can return most products within 14 days of delivery.",
    "3. Refunds\nWe refund to the original payment method.",
]
EXPECTED = ["14 days"]


def test_right_citation_passes_all_checks():
    checks = citation_checks("You have 14 days. [1. Right to return]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": True, "correct": True}

def test_real_chunk_not_matching_the_question_is_valid_but_not_correct():
    checks = citation_checks("original payment method. [3. Refunds]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": True, "correct": False}

def test_fake_citation_next_to_right_one_is_not_valid_but_still_correct():
    checks = citation_checks("You have 14 days. [1. Right to return] [see below]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": False, "correct": True}


def test_refusal_has_no_citation():
    checks = citation_checks("I don't know.", RETRIEVED, EXPECTED)
    assert checks == {"present": False, "valid": False, "correct": False}