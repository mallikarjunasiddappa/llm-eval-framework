"""
Unit tests for the retrieval filter: outdated policy versions are blocked,
current versions and documents without a version (like the FAQ) are allowed.
"""
from langchain_core.documents import Document

from ai_qa.rag.filters import is_current


def test_outdated_version_is_blocked():
    chunk = Document(page_content="Refunds within 5 working days.", metadata={"version": "3.1"})
    assert is_current(chunk) is False, f"outdated chunk was allowed: {chunk.metadata}"


def test_current_version_is_allowed():
    chunk = Document(page_content="Card | 3–5 working days", metadata={"version": "3.2"})
    assert is_current(chunk) is True, f"current chunk was blocked: {chunk.metadata}"


def test_chunk_without_version_is_allowed():
    chunk = Document(page_content="Q: Can I get my money back in cash?", metadata={"source": "faq.txt"})
    assert is_current(chunk) is True, f"FAQ chunk without version was blocked: {chunk.metadata}"