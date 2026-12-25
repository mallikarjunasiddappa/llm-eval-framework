"""
LangChain task 7, step 5b: the complete RAG chain. One invoke with the question
retrieves the top-3 chunks, fills the grounded prompt and returns the answer.
"""
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT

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


def format_docs(docs):
    return "\n\n".join(f"{number}. {doc.page_content}" for number, doc in enumerate(docs, start=1))


template = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the context. If the answer is not in the context, say \"I don't know.\""),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
model = ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | template
    | model
    | StrOutputParser()
)

QUESTIONS = [
    "Can I return opened earphones?",
    "Gift card purchase – when do I get my money back?",
    "Can I pay with Bitcoin?",
]

for question in QUESTIONS:
    print(f"\nQ: {question}")
    print(f"A: {chain.invoke(question)}")
print("\n--- context the model received for Q2 ---")
print(format_docs(retriever.invoke("How long does a refund to a gift card take?")))
