"""
Vector search with real embeddings: index the chunks once, embed the question,
then show the top-k chunks for k=1 and k=3.
"""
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

chunk_vectors = embed(CHUNKS)            # indexing: done once
question_vector = embed([QUESTION])[0]   # query time: done for every question

for k in (1, 3):
    print(f"\ntop-{k}:")
    for score, chunk in top_k(question_vector, chunk_vectors, CHUNKS, k):
        print(f"  {score:.2f}  {chunk}")