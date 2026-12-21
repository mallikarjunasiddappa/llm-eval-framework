"""
Task 17: citations. An experimental prompt BESIDE the main one.
RAG_INSTRUCTIONS (v3) stays untouched until the model migration is finished.
"""
from langchain_core.prompts import ChatPromptTemplate

from ai_qa.rag.pipeline import RAG_INSTRUCTIONS

import re

CITATION = re.compile(r"\[([^\[\]]+)\]")

CITE_INSTRUCTIONS = RAG_INSTRUCTIONS + (
    " After the answer, cite every context section you used: copy the FIRST LINE of that section "
    "exactly, in square brackets, for example [3. Refunds]. "
    "If you say \"I don't know.\", give no citation."
)

CITE_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", CITE_INSTRUCTIONS),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def extract_citations(answer):
    return [title.strip() for title in CITATION.findall(answer)]

def chunk_title(text):
    return text.splitlines()[0].strip()


def citation_checks(answer, retrieved, expected_chunk):
    cited = extract_citations(answer)
    by_title = {chunk_title(text): text for text in retrieved}
    return {
        "present": len(cited) > 0,
        "valid": len(cited) > 0 and all(title in by_title for title in cited),
        "correct": any(expected in by_title[title]
                       for title in cited if title in by_title
                       for expected in expected_chunk),
    }