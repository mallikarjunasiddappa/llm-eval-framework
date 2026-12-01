"""
Embeddings for RAG: turns texts into vectors with OpenAI's embedding model.
Chunks and questions must always use the same model, or their vectors can't be compared.
"""
from ai_qa.llm import get_client

EMBED_MODEL = "text-embedding-3-small"


def embed(texts):
    response = get_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]