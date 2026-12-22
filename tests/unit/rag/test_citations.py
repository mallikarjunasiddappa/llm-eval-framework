from ai_qa.rag.citations import CITE_TEMPLATE, citation_checks
import ai_qa.rag.system as system
from langchain_core.runnables import RunnableSequence

RETRIEVED = [
    "1. Right to return\nYou can return most products within 14 days of delivery.",
    "3. Refunds\nWe refund to the original payment method.",
]
EXPECTED = ["14 days"]


def test_right_citation_passes_all_checks():
    checks = citation_checks("You have 14 days. [1. Right to return]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": True, "correct": True}


def test_real_chunk_not_matching_the_question_is_valid_but_not_correct():
    checks = citation_checks("You have 14 days. [3. Refunds]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": True, "correct": False}


def test_fake_citation_next_to_right_one_is_not_valid_but_still_correct():
    checks = citation_checks("You have 14 days. [1. Right to return] [see below]", RETRIEVED, EXPECTED)
    assert checks == {"present": True, "valid": False, "correct": True}


def test_refusal_has_no_citation():
    checks = citation_checks("I don't know.", RETRIEVED, EXPECTED)
    assert checks == {"present": False, "valid": False, "correct": False}


class FakeStore:
    @classmethod
    def from_documents(cls, chunks, embeddings):
        return cls()

    def as_retriever(self, **kwargs):
        FakeStore.retriever_kwargs = kwargs
        return None


def test_build_rag_uses_the_template_it_is_given(monkeypatch):
    monkeypatch.setattr(system, "InMemoryVectorStore", FakeStore)
    monkeypatch.setattr(system, "OpenAIEmbeddings", lambda model: None)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    _, answer_chain = system.build_rag([], template=CITE_TEMPLATE)
    assert isinstance(answer_chain, RunnableSequence)
    assert answer_chain.first is CITE_TEMPLATE

def test_build_rag_uses_top_k_setting(monkeypatch):
    monkeypatch.setattr(system, "InMemoryVectorStore", FakeStore)
    monkeypatch.setattr(system, "OpenAIEmbeddings", lambda model: None)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setattr(system, "TOP_K", 5)
    system.build_rag([])
    assert FakeStore.retriever_kwargs["search_kwargs"]["k"] == 5