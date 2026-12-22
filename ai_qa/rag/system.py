"""
The RAG system under test: retriever (top-k, current versions only) + answer chain.
Used by the eval report and the eval gate, so both test exactly the same system.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT
from ai_qa.rag.embeddings import EMBED_MODEL
from ai_qa.rag.filters import is_current
from ai_qa.rag.pipeline import RAG_INSTRUCTIONS

TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", RAG_INSTRUCTIONS),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

TOP_K = 3

def build_rag(chunks, k=None, template=TEMPLATE):
    if k is None:
        k = TOP_K
    store = InMemoryVectorStore.from_documents(chunks, OpenAIEmbeddings(model=EMBED_MODEL))
    retriever = store.as_retriever(search_kwargs={"k": k, "filter": is_current})
    answer_chain = template | ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT) | StrOutputParser()
    return retriever, answer_chain