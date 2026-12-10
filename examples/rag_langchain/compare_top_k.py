from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from ai_qa.rag.loading import load_chunks
from ai_qa.rag.search import top_k

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
chunks = load_chunks()
texts = [chunk.page_content for chunk in chunks]

chunk_vectors = embeddings.embed_documents(texts)
store = InMemoryVectorStore.from_documents(chunks, embeddings)

QUESTIONS = [
    "How long does a card refund take?",
    "Can I get my money back in cash?",
    "Can I return opened earphones?",
]

for question in QUESTIONS:
    print(f"\n{question}")

    mine = top_k(embeddings.embed_query(question), chunk_vectors, texts, 3)
    theirs = store.similarity_search_with_score(question, k=3)

    for (my_score, my_text), (doc, lc_score) in zip(mine, theirs):
        print(f"  mine {my_score:.3f} | langchain {lc_score:.3f} | {my_text.splitlines()[0][:40]}")

    same = [text for _, text in mine] == [doc.page_content for doc, _ in theirs]
    print("  same ranking:", same)