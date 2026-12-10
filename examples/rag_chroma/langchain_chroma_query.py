from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from typing import Any

CURRENT_ONLY: dict[str, Any] = {"version": {"$ne": "3.1"}}

load_dotenv()

store = Chroma(
    collection_name="nordhem_policies",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="chroma_db",
)

print("chunks in store:", len(store.get()["ids"]))

QUESTIONS = [
    "How long does a card refund take?",
    "Can I get my money back in cash?",
]

for question in QUESTIONS:
    print(f"\n{question}")
    for chunk, score in store.similarity_search_with_score(
            question, k=3, filter=CURRENT_ONLY
    ):
        first_line = chunk.page_content.splitlines()[0][:50]
        version = chunk.metadata.get("version", "-")
        print(f"  {score:.2f}  {chunk.metadata['source']}  v{version}  | {first_line}")