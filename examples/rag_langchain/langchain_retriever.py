"""
LangChain task 7, step 5a: wrap the vector store as a retriever (the chain-ready
search block) and check it returns the same top-3 sections as before.
"""
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

load_dotenv()

with open("data/docs/returns_policy.md", encoding="utf-8") as file:
    text = file.read()

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")])
chunks = splitter.split_text(text)
for chunk in chunks:
    section = chunk.metadata.get("section", "")
    chunk.page_content = f"{section}\n{chunk.page_content}".strip()

store = InMemoryVectorStore.from_documents(chunks, OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = store.as_retriever(search_kwargs={"k": 3})

results = retriever.invoke("Can I return opened earphones?")

print(f"type: {type(results).__name__}, {len(results)} items")
for number, chunk in enumerate(results, start=1):
    print(f"{number}: {chunk.metadata.get('section', '(title part)')}")