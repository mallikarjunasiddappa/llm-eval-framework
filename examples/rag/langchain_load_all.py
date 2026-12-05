"""
LangChain task 7, step 6a: load all three documents (current policy, old PDF
extract, FAQ), split each in its own way and add source/version metadata to
every chunk. Run directly to print the chunks; import load_chunks() elsewhere.
"""
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


def read(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


def load_chunks():
    # 1. Current policy v3.2: split by headings, heading back into the text
    policy = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")]
    ).split_text(read("data/docs/returns_policy.md"))
    for chunk in policy:
        chunk.page_content = f"{chunk.metadata.get('section', '')}\n{chunk.page_content}".strip()
        chunk.metadata.update({"source": "returns_policy.md", "version": "3.2"})

    # 2. Old PDF extract v3.1: no headings, so split by size
    pdf = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0).create_documents(
        [read("data/docs/returns_policy_v3.1_pdf.txt")],
        metadatas=[{"source": "returns_policy_v3.1_pdf.txt", "version": "3.1"}],
    )

    # 3. FAQ: one chunk per question/answer pair
    faq = [
        Document(page_content=pair.strip(), metadata={"source": "faq.txt"})
        for pair in read("data/docs/faq.txt").split("\n\n")
    ]

    return policy + pdf + faq


if __name__ == "__main__":
    for number, chunk in enumerate(load_chunks(), start=1):
        print(f"\n--- chunk {number}  {chunk.metadata.get('source')}  v{chunk.metadata.get('version', '-')} ---")
        print(chunk.page_content)