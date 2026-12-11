"""
Ingestion: put document chunks into a vector store.
Ids are computed from source + text, so running ingestion again
overwrites the same chunks instead of adding duplicates (idempotent).
"""
import hashlib


def chunk_id(chunk):
    key = f"{chunk.metadata.get('source', '')}\n{chunk.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest(store, chunks):
    sources = {chunk.metadata.get("source") for chunk in chunks}
    if None in sources:
        raise ValueError("every chunk needs a 'source' in its metadata")

    for source in sources:
        store.delete(where={"source": source})

    store.add_documents(chunks, ids=[chunk_id(chunk) for chunk in chunks])