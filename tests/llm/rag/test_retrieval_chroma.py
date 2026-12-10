from typing import Any

import pytest
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from ai_qa.rag.loading import load_chunks

load_dotenv()

CURRENT_ONLY: dict[str, Any] = {"version": {"$ne": "3.1"}}

QUESTIONS = [
    "How long does a refund take?",
    "How long does a card refund take?",
    "Can I return opened earphones?",
]


@pytest.fixture(scope="module")
def chroma_store(tmp_path_factory):
    folder = tmp_path_factory.mktemp("chroma")
    store = Chroma(
        collection_name="test_nordhem",
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory=str(folder),
    )
    store.add_documents(load_chunks())
    return store


@pytest.mark.llm
def test_store_has_all_chunks(chroma_store):
    stored = len(chroma_store.get()["ids"])
    loaded = len(load_chunks())
    assert stored == loaded, f"stored {stored} chunks, expected {loaded}"


@pytest.mark.llm
@pytest.mark.parametrize("question", QUESTIONS)
def test_filter_blocks_outdated_version(chroma_store, question):
    chunks = chroma_store.similarity_search(question, k=3, filter=CURRENT_ONLY)
    found = [(chunk.metadata.get("source"), chunk.metadata.get("version")) for chunk in chunks]
    assert all(version != "3.1" for source, version in found), (
        f"outdated chunk retrieved for {question!r}: {found}"
    )


@pytest.mark.llm
def test_filter_keeps_chunks_without_version(chroma_store):
    chunks = chroma_store.similarity_search(
        "Can I get my money back in cash?", k=3, filter=CURRENT_ONLY
    )
    sources = [chunk.metadata.get("source") for chunk in chunks]
    assert "faq.txt" in sources, f"FAQ chunk (no version) was dropped by the filter: {sources}"