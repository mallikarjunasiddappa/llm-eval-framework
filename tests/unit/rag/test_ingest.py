from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_qa.rag.ingest import ingest

CHUNKS = [
    Document(page_content="Refunds take 3-5 working days.", metadata={"source": "a.md"}),
    Document(page_content="Opened earphones cannot be returned.", metadata={"source": "a.md"}),
    Document(page_content="Q: Cash refund? A: No.", metadata={"source": "faq.txt"}),
]


def make_store(folder):
    return Chroma(
        collection_name="test_ingest",
        embedding_function=DeterministicFakeEmbedding(size=8),
        persist_directory=str(folder),
    )


def test_ingest_twice_keeps_same_count(tmp_path):
    store = make_store(tmp_path)

    ingest(store, CHUNKS)
    ingest(store, CHUNKS)

    count = len(store.get()["ids"])
    assert count == len(CHUNKS), f"expected {len(CHUNKS)} chunks after ingesting twice, got {count}"