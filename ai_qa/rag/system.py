"""
The RAG system under test: retriever (top-k, current versions only) + answer chain.
Used by the eval report and the eval gate, so both test exactly the same system.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ai_qa.llm import DEFAULT_MODEL
from ai_qa.rag.embeddings import EMBED_MODEL
from ai_qa.rag.filters import is_current
from ai_qa.rag.pipeline import RAG_INSTRUCTIONS

TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", RAG_INSTRUCTIONS),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def build_rag(chunks, k=3, template=TEMPLATE):
    store = InMemoryVectorStore.from_documents(chunks, OpenAIEmbeddings(model=EMBED_MODEL))
    retriever = store.as_retriever(search_kwargs={"k": k, "filter": is_current})
    answer_chain = template | ChatOpenAI(model=DEFAULT_MODEL, temperature=0) | StrOutputParser()
    return retriever, answer_chain