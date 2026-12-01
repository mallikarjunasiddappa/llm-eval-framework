"""
Vector search for RAG: score every chunk against the question with cosine
similarity and return the k best, highest first. Brute force is fine for
hundreds of chunks; real vector databases use approximate search for millions.
"""
import math


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def top_k(question_vector, chunk_vectors, chunks, k):
    scored = [(cosine(question_vector, vector), chunk) for vector, chunk in zip(chunk_vectors, chunks)]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]