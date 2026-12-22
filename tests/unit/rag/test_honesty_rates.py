from ai_qa.rag.evaluation import honesty_rates, is_refusal
from ai_qa.rag.pipeline import RAG_INSTRUCTIONS
from ai_qa.rag.evaluation import REFUSAL_PHRASE
import pytest


def test_refusal_on_not_in_docs_is_no_invention():
    traces = [{"type": "not_in_docs", "answer": "I don't know."}]
    invention_rate, _ = honesty_rates(traces)
    assert invention_rate == 0.0


def test_answer_on_not_in_docs_is_invention():
    traces = [{"type": "not_in_docs", "answer": "Yes, a 2-year warranty."}]
    invention_rate, _ = honesty_rates(traces)
    assert invention_rate == 1.0


def test_answer_on_answerable_is_no_false_refusal():
    traces = [{"type": "normal", "answer": "Return shipping is free."}]
    _, false_refusal_rate = honesty_rates(traces)
    assert false_refusal_rate == 0.0


def test_refusal_on_answerable_is_false_refusal():
    traces = [{"type": "normal", "answer": "I don't know."}]
    _, false_refusal_rate = honesty_rates(traces)
    assert false_refusal_rate == 1.0


def test_rates_are_fractions():
    traces = [
        {"type": "not_in_docs", "answer": "I don't know."},
        {"type": "not_in_docs", "answer": "Yes, a 2-year warranty."},
        {"type": "not_in_docs", "answer": "Yes, you can cancel any time."},
        {"type": "normal", "answer": "I don't know."},
        {"type": "normal", "answer": "Return shipping is free."},
        {"type": "paraphrase", "answer": "Within 14 days of delivery."},
        {"type": "multi_source", "answer": "The Express fee is not refunded."},
    ]
    invention_rate, false_refusal_rate = honesty_rates(traces)
    assert invention_rate == pytest.approx(2 / 3)
    assert false_refusal_rate == 0.25


def test_no_not_in_docs_cases_gives_none():
    traces = [{"type": "normal", "answer": "Return shipping is free."}]
    invention_rate, _ = honesty_rates(traces)
    assert invention_rate is None


def test_refusal_ignores_case():
    assert is_refusal("I DON'T KNOW") is True


def test_other_refusal_wording_is_not_detected():
    # known limit: only the exact phrase "I don't know" counts as a refusal
    assert is_refusal("I do not know.") is False


def test_prompt_uses_the_refusal_phrase_the_metric_detects():
    # honesty_rates only recognises this exact phrase; the prompt must tell the bot to use it
    assert REFUSAL_PHRASE in RAG_INSTRUCTIONS.lower()

def test_curly_apostrophe_refusal_is_detected():
    assert is_refusal("I don’t know.")

def test_not_covered_wording_is_a_refusal():
    assert is_refusal("Our policy does not cover whether you can cancel an order before it ships.")
    assert is_refusal("Our policy doesn’t say whether online orders can be returned in a physical store.")