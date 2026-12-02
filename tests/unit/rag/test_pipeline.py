"""
Unit tests for the RAG prompt builder: every chunk must reach the prompt,
numbered in order, and the question must be included.
"""
from ai_qa.rag.pipeline import build_prompt

QUESTION = "Can I get my money back?"
CHUNKS = ["Refunds within 14 days.", "Returns need a receipt."]


def test_every_chunk_is_in_the_prompt():
    prompt = build_prompt(QUESTION, CHUNKS)
    for chunk in CHUNKS:
        assert chunk in prompt, f"chunk missing from prompt: {chunk!r}\nprompt was:\n{prompt}"


def test_chunks_are_numbered_in_order():
    prompt = build_prompt(QUESTION, CHUNKS)
    assert "1. Refunds within 14 days." in prompt, f"chunk 1 not numbered:\n{prompt}"
    assert "2. Returns need a receipt." in prompt, f"chunk 2 not numbered:\n{prompt}"


def test_question_is_in_the_prompt():
    prompt = build_prompt(QUESTION, CHUNKS)
    assert f"Question: {QUESTION}" in prompt, f"question missing:\n{prompt}"