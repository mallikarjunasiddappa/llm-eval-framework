"""
Chunking for RAG: fixed-size chunks with optional overlap, and sentence-based
chunks that never cut a sentence. Sentences end at a full stop followed by
whitespace, so values like 99.50 stay intact.
"""
import re


def chunk_text(text, size, overlap=0):
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def chunk_by_sentences(text, max_size):
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]
    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks