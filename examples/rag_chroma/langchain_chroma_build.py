from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from ai_qa.rag.loading import load_chunks
from ai_qa.rag.ingest import ingest

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION = "nordhem_policies"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

store = Chroma(
    collection_name=COLLECTION,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

ingest(store, load_chunks())

stored = store.get()
print("chunks stored:", len(stored["ids"]))
print("first id:", stored["ids"][0])
print("first metadata:", stored["metadatas"][0])