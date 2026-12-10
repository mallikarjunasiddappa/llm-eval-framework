"""
LangChain task 7, step 6a: print the chunks of all three documents with their
source/version metadata. The loading logic lives in ai_qa/rag/loading.py.
"""
from ai_qa.rag.loading import load_chunks


if __name__ == "__main__":
    for number, chunk in enumerate(load_chunks(), start=1):
        print(f"\n--- chunk {number}  {chunk.metadata.get('source')}  v{chunk.metadata.get('version', '-')} ---")
        print(chunk.page_content)