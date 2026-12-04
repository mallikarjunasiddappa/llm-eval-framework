"""
LangChain task 7, step 1: split the same policy text with LangChain's default
RecursiveCharacterTextSplitter and with my own chunk_by_sentences, and compare.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ai_qa.rag.chunking import chunk_by_sentences

POLICY = (
    "Refund policy. Refunds are possible within 14 days of delivery. "
    "The product must be unused and in its original packaging. "
    "Refunds are paid back to the original payment method within 5 working days. "
    "Shipping. Standard delivery takes 3-5 working days. "
    "Express delivery costs 99.50 SEK and arrives the next working day."
)


def show(title, chunks):
    print(f"--- {title}: {len(chunks)} chunks ---")
    for number, chunk in enumerate(chunks, start=1):
        print(f"{number}: {chunk}")


sentence_splitter = RecursiveCharacterTextSplitter(
    chunk_size=130,
    chunk_overlap=0,
    separators=[r"(?<=\. )", " ", ""],
    is_separator_regex=True,
)
show("LangChain with sentence separator", sentence_splitter.split_text(POLICY))
show("my chunk_by_sentences", chunk_by_sentences(POLICY, 130))