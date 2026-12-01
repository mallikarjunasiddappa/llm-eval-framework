"""
Unit tests for vector search: the best-matching chunk must come first,
so a wrong sort direction is caught before it reaches the LLM.
"""
from ai_qa.rag.search import top_k

CHUNKS = ["Refunds within 14 days.", "Returns need a receipt.", "Shipping takes 2 days."]
VECTORS = [[0.9, 0.1], [0.6, 0.4], [0.1, 0.9]]
QUESTION = [1, 0]


def test_best_match_comes_first():
    results = top_k(QUESTION, VECTORS, CHUNKS, k=3)
    best_chunk = results[0][1]
    assert best_chunk == "Refunds within 14 days.", f"wrong order, results were: {results}"
    

def test_returns_exactly_k_results():
    results = top_k(QUESTION, VECTORS, CHUNKS, k=2)
    assert len(results) == 2, f"expected 2 results, got {len(results)}: {results}"


def test_k_larger_than_chunks_returns_all():
    results = top_k(QUESTION, VECTORS, CHUNKS, k=5)
    assert len(results) == 3, f"expected all 3 chunks, got {len(results)}: {results}"


def test_scores_sorted_high_to_low():
    results = top_k(QUESTION, VECTORS, CHUNKS, k=3)
    scores = [score for score, chunk in results]
    assert scores == sorted(scores, reverse=True), f"not sorted high to low: {scores}"