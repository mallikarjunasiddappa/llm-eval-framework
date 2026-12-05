"""
LangChain task 7, step 6b: put the current policy, the old PDF version and the
FAQ in one vector store and show which chunks (with source and version) are
retrieved for a question where the versions disagree.
"""
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from examples.rag.langchain_load_all import load_chunks

load_dotenv()

store = InMemoryVectorStore.from_documents(load_chunks(), OpenAIEmbeddings(model="text-embedding-3-small"))

QUESTIONS = [
    "How long does a card refund take?",
    "Can I get my money back in cash?",
]

for question in QUESTIONS:
    print(f"\n{question}")
    for chunk, score in store.similarity_search_with_score(question, k=3):
        first_line = chunk.page_content.splitlines()[0][:50]
        version = chunk.metadata.get("version", "-")
        print(f"  {score:.2f}  {chunk.metadata['source']}  v{version}  | {first_line}")