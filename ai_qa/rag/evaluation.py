"""
RAG evaluation harness: score one test case and decide where it failed.
Retrieval and answer are scored separately, then classified (the 2x2 table).
"""
import re


def retrieval_hit(retrieved_texts, expected_chunk):
    if not expected_chunk:
        return None
    return any(expected in text for text in retrieved_texts for expected in expected_chunk)

def reciprocal_rank(retrieved_texts, expected_chunk):
    if not expected_chunk:
        return None
    for rank, text in enumerate(retrieved_texts, start=1):
        if any(expected in text for expected in expected_chunk):
            return 1 / rank
    return 0.0

def normalize(text):
    return text.lower().replace("’", "'").replace("‘", "'")

def answer_correct(answer, expected_any):
    answer = normalize(answer)
    return any(re.search(r"\b" + re.escape(normalize(phrase)) + r"\b", answer) for phrase in expected_any)

def classify(hit, correct):
    if hit is None:
        return "pass" if correct else "invented_answer"
    if hit and correct:
        return "pass"
    if hit and not correct:
        return "generation_failure"
    if correct:
        return "correct_by_luck"
    return "retrieval_failure"


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def run_case(case, retriever, answer_chain):
    question = case["question"]
    docs = retriever.invoke(question)
    retrieved = [doc.page_content for doc in docs]
    answer = answer_chain.invoke({"context": format_docs(docs), "question": question})

    hit = retrieval_hit(retrieved, case["expected_chunk"])
    correct = answer_correct(answer, case["expected_any"])

    return {
        "id": case["id"],
        "type": case["type"],
        "question": question,
        "retrieved": retrieved,
        "answer": answer,
        "hit": hit,
        "correct": correct,
        "result": classify(hit, correct),
    }


REFUSAL_PHRASE = "i don't know"


def is_refusal(answer):
    return REFUSAL_PHRASE in normalize(answer)


def honesty_rates(traces):
    """Invention rate on not_in_docs cases and false refusal rate on answerable cases.

    traces: list of dicts with "type" and "answer". A rate is None when there are no cases of that kind.
    """
    unanswerable = [t for t in traces if t["type"] == "not_in_docs"]
    answerable = [t for t in traces if t["type"] != "not_in_docs"]
    invented = sum(not is_refusal(t["answer"]) for t in unanswerable)
    refused = sum(is_refusal(t["answer"]) for t in answerable)
    invention_rate = invented / len(unanswerable) if unanswerable else None
    false_refusal_rate = refused / len(answerable) if answerable else None
    return invention_rate, false_refusal_rate