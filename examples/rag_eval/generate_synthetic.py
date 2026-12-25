"""
Task 13: generate synthetic test cases from the current chunks with an LLM.
Output goes to data/rag_synthetic.json — NEVER straight into the golden set.
"""
import json
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.filters import is_current
from ai_qa.llm import DEFAULT_MODEL, REASONING_EFFORT

load_dotenv()

PROMPT = ChatPromptTemplate.from_template(
    "You write test questions for a customer-support bot of an online shop.\n"
    "Read the text below and write 2 questions a real customer could ask that this text answers.\n"
    "For each, give the correct answer using only the text.\n"
    'Reply with JSON only: [{{"question": "...", "answer": "..."}}, ...]\n\n'
    "Text:\n{chunk}"
)
generator = PROMPT | ChatOpenAI(model=DEFAULT_MODEL, reasoning_effort=REASONING_EFFORT) | JsonOutputParser()

synthetic = []
for chunk in load_chunks():
    if not is_current(chunk):
        continue
    for item in generator.invoke({"chunk": chunk.page_content}):
        synthetic.append({
            "question": item["question"],
            "answer": item["answer"],
            "source_chunk": chunk.page_content,
        })

with open("data/rag_synthetic.json", "w", encoding="utf-8") as file:
    json.dump(synthetic, file, indent=2, ensure_ascii=False)

print(f"{len(synthetic)} synthetic cases written")
for case in synthetic:
    print(f"- {case['question']}\n    -> {case['answer']}")