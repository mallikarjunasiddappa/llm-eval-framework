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

def test_reingest_changed_document_replaces_old_chunks(tmp_path):
    store = make_store(tmp_path)
    ingest(store, CHUNKS)

    updated_a = [
        Document(page_content="Refunds take 2-4 working days.", metadata={"source": "a.md"}),
        CHUNKS[1],
    ]
    ingest(store, updated_a)

    texts = store.get()["documents"]
    assert "Refunds take 3-5 working days." not in texts, f"stale chunk still stored: {texts}"
    assert "Refunds take 2-4 working days." in texts, f"updated chunk missing: {texts}"
    assert "Q: Cash refund? A: No." in texts, f"other document was deleted: {texts}"