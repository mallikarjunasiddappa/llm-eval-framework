"""
LangChain task 7, step 4: embed the header-based chunks, store them in an
in-memory vector store and show the top-3 sections with scores per question.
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

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
store = InMemoryVectorStore.from_documents(chunks, embeddings)

QUESTIONS = [
    "Can I return opened earphones?",
    "How long does a refund to a gift card take?",
    "What does shipping cost?",
]

for question in QUESTIONS:
    print(f"\n{question}")
    for chunk, score in store.similarity_search_with_score(question, k=3):
        print(f"  {score:.2f}  {chunk.metadata.get('section', '(title part)')}")