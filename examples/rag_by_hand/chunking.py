"""
Chunking demo: splits a small policy document into chunks with different
settings, so you can see where rules and values get cut.
"""
from ai_qa.rag.chunking import chunk_text, chunk_by_sentences

POLICY = (
    "Refund policy. Refunds are possible within 14 days of delivery. "
    "The product must be unused and in its original packaging. "
    "Refunds are paid back to the original payment method within 5 working days. "
    "Shipping. Standard delivery takes 3-5 working days. "
    "Express delivery costs 99.50 SEK and arrives the next working day."
)


def show(size, overlap=0):
    chunks = chunk_text(POLICY, size, overlap)
    print(f"--- size={size}, overlap={overlap}: {len(chunks)} chunks ---")
    for number, chunk in enumerate(chunks, start=1):
        print(f"{number}: {chunk}")


def show_sentences(max_size):
    chunks = chunk_by_sentences(POLICY, max_size)
    print(f"--- sentences, max_size={max_size}: {len(chunks)} chunks ---")
    for number, chunk in enumerate(chunks, start=1):
        print(f"{number}: {chunk}")


print(f"document length: {len(POLICY)} characters")
show(60)
show(400)
show(60, overlap=20)
show_sentences(130)