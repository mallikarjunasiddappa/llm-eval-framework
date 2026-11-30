"""
Chunking demo: splits a small policy document into fixed-size chunks with
optional overlap, so you can see where rules get cut.
"""

POLICY = (
    "Refund policy. Refunds are possible within 14 days of delivery. "
    "The product must be unused and in its original packaging. "
    "Refunds are paid back to the original payment method within 5 working days. "
    "Shipping. Standard delivery takes 3-5 working days. "
    "Express delivery costs 99.50 SEK and arrives the next working day."
)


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
    sentences = [s.strip() + "." for s in text.split(".") if s.strip()]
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
show(60, overlap=20)    #overlap=20 → each new chunk starts 20 characters before the previous chunk ended, so those 20 characters appear in both chunks

show_sentences(130)