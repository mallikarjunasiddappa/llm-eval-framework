from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from examples.rag.langchain_load_all import load_chunks

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION = "nordhem_policies"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

store = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

store.add_documents(load_chunks())

stored = store.get()
print("chunks stored:", len(stored["ids"]))
print("first id:", stored["ids"][0])
print("first metadata:", stored["metadatas"][0])