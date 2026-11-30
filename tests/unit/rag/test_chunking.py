"""
Unit tests for the chunkers: important values like prices must survive chunking,
no text may be lost, and an overlap that never moves forward must be rejected.
"""
import pytest
from ai_qa.rag.chunking import chunk_text, chunk_by_sentences

POLICY = "Refunds are possible within 14 days. Express delivery costs 99.50 SEK and arrives the next working day."


def test_price_survives_sentence_chunking():
    chunks = chunk_by_sentences(POLICY, 200)
    assert any("99.50 SEK" in chunk for chunk in chunks), f"price broken, chunks were: {chunks}"


def test_no_text_lost_without_overlap():
    assert "".join(chunk_text(POLICY, 30)) == POLICY


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text(POLICY, 20, overlap=20)

def test_email_survives_sentence_chunking():
    text = "Write to anna.split@gmail.com for refunds. We reply in 24 hours."
    chunks = chunk_by_sentences(text, 200)
    assert any("anna.split@gmail.com" in chunk for chunk in chunks), f"email broken, chunks were: {chunks}"