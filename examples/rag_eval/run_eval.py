"""
Task 8, step 5: run the RAG eval set through the real system and print a report.
"""
import json
from collections import Counter

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ai_qa.llm import DEFAULT_MODEL
from ai_qa.rag.evaluation import run_case
from ai_qa.rag.filters import is_current
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.pipeline import RAG_INSTRUCTIONS

load_dotenv()

with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = json.load(file)

store = InMemoryVectorStore.from_documents(load_chunks(), OpenAIEmbeddings(model="text-embedding-3-small"))
retriever = store.as_retriever(search_kwargs={"k": 3, "filter": is_current})

template = ChatPromptTemplate.from_messages([
    ("system", RAG_INSTRUCTIONS),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
answer_chain = template | ChatOpenAI(model=DEFAULT_MODEL, temperature=0) | StrOutputParser()

traces = [run_case(case, retriever, answer_chain) for case in CASES]

for trace in traces:
    print(f"{trace['id']:<22} {trace['type']:<17} hit={str(trace['hit']):<5} "
          f"correct={str(trace['correct']):<5} {trace['result']}")

print("\nSummary:", dict(Counter(trace["result"] for trace in traces)))
passed = sum(trace["result"] == "pass" for trace in traces)
print(f"Pass rate: {passed}/{len(traces)}")

for trace in traces:
    if trace["result"] != "pass":
        print(f"\n--- {trace['id']}: {trace['result']} ---")
        print("Q:", trace["question"])
        print("A:", trace["answer"])
        for number, text in enumerate(trace["retrieved"], start=1):
            print(f"  {number}. {text.splitlines()[0][:70]}")