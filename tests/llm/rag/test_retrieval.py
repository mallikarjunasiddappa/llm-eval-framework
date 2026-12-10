"""
Retrieval test with real embeddings (hit@k): for a refund question, at least one
refund chunk must be in the top-k, even with a hard negative ("keys") in the index.
"""
import pytest
from ai_qa.rag.embeddings import embed
from ai_qa.rag.search import top_k

QUESTION = "Can I get my money back?"
CHUNKS = [
    "Refunds are possible within 14 days if the product is unused.",
    "You can return an item and get a refund within two weeks.",
    "Our support team is open Monday to Friday.",
    "The museum is closed on Mondays.",
    "Can I get my keys back from the front desk?",
]
RELEVANT = {CHUNKS[0], CHUNKS[1]}
k=3

@pytest.mark.llm
def test_refund_chunk_in_top_3():
    chunk_vectors = embed(CHUNKS)
    question_vector = embed([QUESTION])[0]
    results = top_k(question_vector, chunk_vectors, CHUNKS, k=k)
    retrieved = [chunk for score, chunk in results]
    assert any(chunk in RELEVANT for chunk in retrieved), f"no refund chunk in top-{k}: {results}"