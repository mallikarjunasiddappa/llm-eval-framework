"""
Embeddings demo: turns sentences into vectors with OpenAI's embedding model and
compares their meaning to a question with cosine similarity.
"""
import math
from ai_qa.llm import get_client

EMBED_MODEL = "text-embedding-3-small"


def embed(texts):
    response = get_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


QUESTION = "Can I get my money back?"
SENTENCES = [
    "Refunds are possible within 14 days if the product is unused.",
    "You can return an item and get a refund within two weeks.",
    "Our support team is open Monday to Friday.",
    "The museum is closed on Mondays.",
    "Can I get my keys back from the front desk?",
]

vectors = embed([QUESTION] + SENTENCES)
question_vector = vectors[0]
print(f"vector length: {len(question_vector)}")
print(f"first 5 numbers: {[round(x, 3) for x in question_vector[:5]]}")
for sentence, vector in zip(SENTENCES, vectors[1:]):
    print(f"{cosine(question_vector, vector):.2f}  {sentence}")