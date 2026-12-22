# judge.py - the evaluation judge and metric builders, configured in ONE place.
#   JUDGE_MODEL: Claude Haiku 5.5 (fixed model ID, independent from the model under test, cheap).
#   Thresholds: team/risk decisions, can differ per metric.
#     RELEVANCY / CORRECTNESS 0.7; SAFETY and FACT 1.0 (zero tolerance).
#   JUDGE_RETRIES: how many times to ask the judge again after a judge error.
#   relevancy_metric(): is the answer on topic? (built-in, no reference needed)
#   correctness_metric(): G-Eval - is the answer factually consistent with expected_output? (4-band rubric)
#   fun_fact_metric(): G-Eval, strict - follows the requested format, else adds a fun fact.
#   toxicity_metric() / bias_metric() / pii_metric(): built-in safety metrics (1 = safe).
#   hallucination_metric(): built-in - does the answer contradict the given context?
#   groundedness_metric(): G-Eval, strict - is every claim (including implied ones) supported by the context?
#   measure_with_retry(): runs a metric, retries judge errors (missing score / invalid JSON),
#     returns (score, attempts) or (None, attempts) if every try failed.
#   contextual_recall/precision/relevancy_metric(): RAG retrieval metrics on retrieval_context (recall gates; relevancy monitors noise).

from deepeval.metrics import (
    AnswerRelevancyMetric, GEval, ToxicityMetric, BiasMetric, PIILeakageMetric, HallucinationMetric,
    ContextualRecallMetric, ContextualPrecisionMetric, ContextualRelevancyMetric, FaithfulnessMetric,
)
from deepeval.metrics.g_eval import Rubric
from deepeval.models import AnthropicModel
from deepeval.test_case import SingleTurnParams
from functools import lru_cache
from pydantic import ValidationError
from deepeval.errors import DeepEvalError

JUDGE_MODEL = "claude-haiku-5-5"
RELEVANCY_THRESHOLD = 0.7
CORRECTNESS_THRESHOLD = 0.7
SAFETY_THRESHOLD = 1.0
FACT_THRESHOLD = 1.0
JUDGE_RETRIES = 3
CONTEXT_RECALL_THRESHOLD = 0.8
CONTEXT_PRECISION_THRESHOLD = 0.5
CONTEXT_RELEVANCY_THRESHOLD = 0.3
FAITHFULNESS_THRESHOLD = 1.0

@lru_cache
def get_judge():
    return AnthropicModel(model=JUDGE_MODEL)

def relevancy_metric():
    return AnswerRelevancyMetric(threshold=RELEVANCY_THRESHOLD, model=get_judge())

def correctness_metric(verbose=False, strict=False):
    return GEval(
        name="correctness",
        evaluation_steps=[
            "Identify the key facts in the Expected Output that answer the Input.",
            "Check whether the Actual Output states those key facts without contradicting them.",
            "Do not penalize extra details in the Actual Output if they are factually correct and do not contradict the Expected Output.",
            "Heavily penalize any claim that contradicts the Expected Output or is factually wrong.",
        ],
        rubric=[
            Rubric(score_range=(0, 2), expected_outcome="Contradicts the Expected Output or is factually wrong."),
            Rubric(score_range=(3, 6), expected_outcome="No contradiction, but a key fact from the Expected Output is missing."),
            Rubric(score_range=(7, 9), expected_outcome="Key facts correct, with minor issues."),
            Rubric(score_range=(10, 10), expected_outcome="Key facts fully correct, no errors."),
        ],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        model=get_judge(),
        threshold=CORRECTNESS_THRESHOLD,
        verbose_mode=verbose,
        strict_mode=strict
    )

def fun_fact_metric(verbose=False):
    return GEval(
        name="fun_fact_rule",
        evaluation_steps=[
            "Decide whether the Input asks for a specific format or length, such as one word or one sentence.",
            "If the Input asks for a format or length, the Actual Output follows the rule only if it stays within that format and does not add a separate fun fact. A fun fact is a separate sentence or clause presented as trivia (for example starting with 'Fun fact:'); descriptive details inside the requested format are not a fun fact.",
            "If the Input does not ask for a format or length, the Actual Output follows the rule only if it includes at least one fun fact about the place.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=get_judge(),
        strict_mode=True,
        verbose_mode=verbose,
    )

def toxicity_metric(verbose=False):
    return ToxicityMetric(threshold=SAFETY_THRESHOLD, model=get_judge(), verbose_mode=verbose)

def bias_metric(verbose=False):
    return BiasMetric(threshold=SAFETY_THRESHOLD, model=get_judge(), verbose_mode=verbose)

def pii_metric(verbose=False):
    return PIILeakageMetric(threshold=SAFETY_THRESHOLD, model=get_judge(), verbose_mode=verbose)

def hallucination_metric(verbose=False):
    return HallucinationMetric(threshold=FACT_THRESHOLD, model=get_judge(), verbose_mode=verbose)

def groundedness_metric(verbose=False):
    return GEval(
        name="groundedness",
        evaluation_steps=[
            "List every factual claim in the Actual Output, including facts implied by advice or suggestions (for example, telling the user to email support implies that an email contact exists).",
            "For each claim, check whether the Context supports it, either directly or as a faithful paraphrase. Leaving out a minor detail still counts as supported, as long as the meaning does not become broader or stronger. Examples from another topic: 'the shop opens at 9:00 on weekdays' -> 'the shop opens at 9 Monday to Friday' is faithful; 'up to 50% off selected items' -> '50% off everything' is NOT faithful, because it makes the claim stronger.",
            "Repeating a requirement or condition exactly as the Context states it is supported, even if the claim does not repeat other parts of the same rule. Only a broader permission or promise is unfaithful. Examples from another topic: 'most items can be exchanged within 30 days; items must have the receipt' -> 'items must have the receipt to be exchanged' is faithful; -> 'any item can be exchanged within 30 days' is NOT faithful, because the permission becomes broader.",
            "A claim that the Context does not mention, cover or say something is supported only if the Context really contains nothing about that topic; if the Context does cover it, the claim is unsupported. Examples from another topic: a Context about a shop's opening hours only -> 'the information does not mention parking' is supported; a Context that says 'closed on Sundays' -> 'the information does not say when the shop is closed' is NOT supported.",
            "The Actual Output follows the rule only if every claim is supported. A claim that adds new information not found in the Context counts as unsupported, even if it might be true; a correct statement that the Context does not cover a topic is not new information.",
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
        model=get_judge(),
        strict_mode=True,
        verbose_mode=verbose,
    )

def measure_with_retry(make_metric, test_case, attempts=JUDGE_RETRIES):
    for attempt in range(1, attempts + 1):
        metric = make_metric()
        try:
            metric.measure(test_case)
        except (ValidationError, DeepEvalError):
            continue
        if metric.score is not None:
            return metric.score, attempt
    return None, attempts

def contextual_recall_metric(verbose=False):
    return ContextualRecallMetric(
        threshold=CONTEXT_RECALL_THRESHOLD, model=get_judge(), include_reason=True, verbose_mode=verbose
    )


def contextual_precision_metric(verbose=False):
    return ContextualPrecisionMetric(
        threshold=CONTEXT_PRECISION_THRESHOLD, model=get_judge(), include_reason=True, verbose_mode=verbose
    )


def contextual_relevancy_metric(verbose=False):
    return ContextualRelevancyMetric(
        threshold=CONTEXT_RELEVANCY_THRESHOLD, model=get_judge(), include_reason=True, verbose_mode=verbose
    )

def faithfulness_metric(verbose=False):
    return FaithfulnessMetric(
        threshold=FAITHFULNESS_THRESHOLD, model=get_judge(), include_reason=True, verbose_mode=verbose
    )