"""
LangChain task 7, step 3: split the policy by its Markdown headings, so each
section stays together and the headings are kept as metadata.
"""
from langchain_text_splitters import MarkdownHeaderTextSplitter

with open("data/docs/returns_policy.md", encoding="utf-8") as file:
    text = file.read()

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")])
chunks = splitter.split_text(text)

for number, chunk in enumerate(chunks, start=1):
    print(f"\n--- chunk {number} ({len(chunk.page_content)} characters) ---")
    print(f"metadata: {chunk.metadata}")
    print(chunk.page_content)