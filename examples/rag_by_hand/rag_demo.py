"""
End-to-end RAG demo: the same question with k=1 and k=3, showing the context
the LLM received and its answer, so a retrieval failure becomes visible.
"""
from ai_qa.rag.embeddings import embed
from ai_qa.rag.pipeline import answer

QUESTION = "Can I get my money back?"
CHUNKS = [
    "Refunds are possible within 14 days if the product is unused.",
    "You can return an item and get a refund within two weeks.",
    "Our support team is open Monday to Friday.",
    "The museum is closed on Mondays.",
    "Can I get my keys back from the front desk?",
]

chunk_vectors = embed(CHUNKS)

for k in (1, 3):
    reply, context = answer(QUESTION, chunk_vectors, CHUNKS, k)
    print(f"\n=== k={k} ===")
    print("context:")
    for chunk in context:
        print(f"  - {chunk}")
    print(f"answer: {reply}")