"""
RAG evaluation harness: score one test case and decide where it failed.
Retrieval and answer are scored separately, then classified (the 2x2 table).
"""
import re


def retrieval_hit(retrieved_texts, expected_chunk):
    if not expected_chunk:
        return None
    return any(expected in text for text in retrieved_texts for expected in expected_chunk)


def answer_correct(answer, expected_any):
    answer = answer.lower()
    return any(re.search(r"\b" + re.escape(phrase.lower()) + r"\b", answer) for phrase in expected_any)


def classify(hit, correct):
    if hit is None:
        return "pass" if correct else "invented_answer"
    if hit and correct:
        return "pass"
    if hit and not correct:
        return "generation_failure"
    if correct:
        return "correct_by_luck"
    return "retrieval_failure"