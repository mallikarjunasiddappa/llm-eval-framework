"""
LangChain task 7, step 2: load a realistic policy document and split it with
the default RecursiveCharacterTextSplitter, to see whether sections and the
table stay together.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("data/docs/returns_policy.md", encoding="utf-8") as file:
    text = file.read()

print(f"document length: {len(text)} characters")

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
chunks = splitter.split_text(text)

for number, chunk in enumerate(chunks, start=1):
    print(f"\n--- chunk {number} ({len(chunk)} characters) ---")
    print(chunk)