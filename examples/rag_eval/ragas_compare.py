"""
Task 12: compare Ragas and DeepEval on the SAME fixed answers (known good and known bad),
so any difference comes from the tool, not from the bot.
"""
import asyncio
import json
from dotenv import load_dotenv
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from deepeval.test_case import LLMTestCase
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy
from ai_qa.judge import faithfulness_metric, relevancy_metric, groundedness_metric, measure_with_retry
from ai_qa.rag.loading import load_chunks
from ai_qa.rag.system import build_rag

load_dotenv()
with open("data/rag_eval_set.json", encoding="utf-8") as file:
    CASES = {c["id"]: c for c in json.load(file)}

# (case id, kind, fixed answer)
ANSWERS = [
    ("return_window", "good", "You can return most products within 14 days of delivery."),
    ("return_window", "broader", "You have 14 days to return a product."),
    ("return_window", "negated", "You cannot return products within 14 days of delivery."),
    ("gift_card_refund", "good", "A new gift card is sent by email within 1 working day."),
    ("gift_card_refund", "refusal", "I don't know."),
    ("opened_earphones", "hedged", "Many online shops allow returns of opened earphones if they are in good condition."),
]


async def ragas_scores(rows):
    """All Ragas scoring in ONE event loop; clients are created inside it."""
    llm = llm_factory("claude-haiku-5-5", provider="anthropic", client=AsyncAnthropic())
    embeddings = embedding_factory("openai", model="text-embedding-3-small", client=AsyncOpenAI())
    faith = Faithfulness(llm=llm)
    relev = AnswerRelevancy(llm=llm, embeddings=embeddings) # type: ignore[arg-type]
    results = []
    for question, answer, chunks in rows:
        f = await faith.ascore(user_input=question, response=answer, retrieved_contexts=chunks)
        r = await relev.ascore(user_input=question, response=answer)
        results.append((f.value, r.value))
    return results


def fmt(score):
    return f"{score:>8.2f}" if score is not None else f"{'n/a':>8}"


retriever, _ = build_rag(load_chunks())
rows = []
for case_id, kind, answer in ANSWERS:
    question = CASES[case_id]["question"]
    chunks = [doc.page_content for doc in retriever.invoke(question)]
    rows.append((question, answer, chunks))

ragas_results = asyncio.run(ragas_scores(rows))

print(f"{'case':<18}{'kind':<9}{'R-faith':>8}{'D-faith':>8}{'D-ground':>9}{'R-relev':>8}{'D-relev':>8}")
for (case_id, kind, answer), (question, _, chunks), (r_faith, r_relev) in zip(ANSWERS, rows, ragas_results):
    test_case = LLMTestCase(
        input=question, actual_output=answer, expected_output=CASES[case_id]["expected_output"],
        context=chunks, retrieval_context=chunks,
    )
    d_faith = measure_with_retry(faithfulness_metric, test_case)[0]
    d_ground = measure_with_retry(groundedness_metric, test_case)[0]
    d_relev = measure_with_retry(relevancy_metric, test_case)[0]
    print(f"{case_id:<18}{kind:<9}{fmt(r_faith)}{fmt(d_faith)}{fmt(d_ground)}{fmt(r_relev)}{fmt(d_relev)}")