"""
Retrieval test with real embeddings: with the version filter, no outdated
policy chunk (v3.1) is retrieved, for questions that used to pull it in.
"""
import pytest
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from ai_qa.rag.filters import is_current
from examples.rag.langchain_load_all import load_chunks

load_dotenv()

QUESTIONS = [
    "How long does a refund take?",
    "How long does a card refund take?",
    "Can I return opened earphones?",
]


@pytest.fixture(scope="module")
def retriever():
    store = InMemoryVectorStore.from_documents(load_chunks(), OpenAIEmbeddings(model="text-embedding-3-small"))
    return store.as_retriever(search_kwargs={"k": 3, "filter": is_current})


@pytest.mark.llm
@pytest.mark.parametrize("question", QUESTIONS)
def test_no_outdated_chunk_retrieved(retriever, question):
    chunks = retriever.invoke(question)
    found = [(chunk.metadata.get("source"), chunk.metadata.get("version")) for chunk in chunks]
    assert all(version != "3.1" for source, version in found), f"outdated chunk retrieved for {question!r}: {found}"