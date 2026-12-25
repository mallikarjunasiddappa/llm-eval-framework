"""
LangChain task 7, experiment A: the full RAG chain over all documents (current
policy, old PDF version, FAQ). Prints the retrieved context and the answer for
a question where the two policy versions disagree.
"""
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT

from ai_qa.rag.loading import load_chunks

load_dotenv()

store = InMemoryVectorStore.from_documents(load_chunks(), OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = store.as_retriever(
    search_kwargs={"k": 3, "filter": lambda chunk: chunk.metadata.get("version") != "3.1"}
)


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

QUESTION = "How long does a refund take?"

print("--- context the model receives ---")
print(format_docs(retriever.invoke(QUESTION)))
print("\n--- answer ---")
print(chain.invoke(QUESTION))