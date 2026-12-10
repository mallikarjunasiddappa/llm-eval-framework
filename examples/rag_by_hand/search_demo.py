from ai_qa.rag.search import top_k

CHUNKS = ["Refunds within 14 days.", "Returns need a receipt.", "Shipping takes 2 days."]
VECTORS = [[0.9, 0.1], [0.6, 0.4], [0.1, 0.9]]
QUESTION = [1, 0]

for score, chunk in top_k(QUESTION, VECTORS, CHUNKS, k=2):
    print(f"{score:.2f}  {chunk}")