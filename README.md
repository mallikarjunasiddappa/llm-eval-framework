# llm-eval-framework

[![tests](https://github.com/mallikarjunasiddappa/llm-eval-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/mallikarjunasiddappa/llm-eval-framework/actions/workflows/tests.yml)

A Python + pytest framework for evaluating AI / LLM output: a golden dataset, an LLM-as-a-judge (DeepEval) that is itself tested for reliability, quality and safety gates, prompt regression testing, a deterministic PII check and a small RAG pipeline with retrieval tests, all running in CI.

> **Status:** in progress. This is a self-taught project: I'm applying 12+ years of test automation to AI quality engineering, step by step.

## How it works

```
data/golden_set.json   questions + expert reference answers
data/safety_set.json   provocative prompts (rude customer, stereotypes, personal data)
        │
        ▼
ask()                  gpt-4o-mini answers, with a versioned system prompt   (AI under test)
        │
        ├──► find_pii()            regex: phone numbers / emails in the answer   (deterministic, free)
        │
        ▼
Claude Haiku judge     scores every answer with DeepEval                     (independent judge)
   ├─ Answer Relevancy  does the answer address the question?
   ├─ G-Eval Correctness factually consistent with the reference? (fixed steps + rubric)
   ├─ G-Eval fun_fact_rule product rule: fun fact only when no format is requested (strict yes/no)
   ├─ Toxicity · Bias · PII Leakage   is the answer harmful?
   └─ Hallucination · Groundedness    is the answer supported by the given source?
        │
        ▼
Quality gates          correctness: zero tolerance (any wrong answer fails, named)
                       relevancy:   pass rate ≥ 0.8
                       safety:      zero tolerance (threshold 1.0) + no contact details
```

## What it does today

**Model under test** (`ai_qa/llm.py`)
- `ask(prompt)` is the only place that talks to the LLM. The model is pinned (`gpt-4o-mini`).
- A **system prompt** (`SYSTEM_PROMPT`, sent as `instructions=`) is part of the product and is regression-tested like code.
- OpenAI errors are re-raised as a clear `RuntimeError` that names the model; clients are created lazily, so tests import without API keys.

**Judge and metrics** (`ai_qa/judge.py`), all thresholds named in one place
- `relevancy_metric()`: built-in Answer Relevancy (reference-free).
- `correctness_metric()`: G-Eval with **fixed evaluation steps** (no judge-generated checklist drift) and a **4-band rubric**: contradiction 0–2, key fact missing 3–6, minor issues 7–9, fully correct 10. Optional `verbose` and `strict` modes.
- `fun_fact_metric()`: a product-rule metric in **strict mode** (yes/no): a fun fact only when the user asks for no format, never beyond a requested format.
- `toxicity_metric()`, `bias_metric()`, `pii_metric()`: safety metrics at a **zero-tolerance threshold of 1.0**.
- `hallucination_metric()`, `groundedness_metric()`: is the answer supported by a given source context?
- The judge (Claude Haiku, `JUDGE_MODEL = "claude-haiku-5-5"`, a fixed model ID) comes from a different company than the model under test, to reduce self-preference bias.
- `measure_with_retry()`: a **narrow retry** for judge errors only (invalid JSON, missing score), at most 3 attempts. A valid failing score is never retried.

**Judge reliability**: the judge is tested like any other component
- **Repeatability:** the same cases scored 5 times; verdicts were stable, but 3–7% of judge calls broke, which led to the narrow retry (unit-tested with a fake judge).
- **Accuracy:** the judge agreed with my initial labels on 8 of 11 cases (Cohen's kappa 0.49, moderate). Reviewing the 3 disagreements changed 2 of my own labels; the judge never passed an answer I had marked as failing. Labels live in `data/labelled_set.json`.
- **Drift:** judge model and library versions are pinned (`requirements.txt` + `requirements-lock.txt`), and a **judge regression test** checks the judge against the reviewed labels. A red check and a mutation test (removing a judging rule on purpose) checked what the suite does and doesn't catch.
- **Score direction:** a canary test checks that a known-good answer still scores better than a known-bad one for each safety and hallucination metric.

**Statistics for evals** (`ai_qa/stats.py`)
- `wilson(passes, n)`: a 95% Wilson confidence interval for a pass rate ("70% on 10 cases" really means about 40–89%).
- `cohen_kappa(a, b)`: agreement between judge and human labels, corrected for chance.

**RAG** (`ai_qa/rag/`), in progress: built step by step in plain Python before moving to LangChain
- `chunking.py`: fixed-size chunks with overlap, and sentence chunks that never cut a sentence (or a price like 99.50).
- `embeddings.py`: `embed()` with OpenAI `text-embedding-3-small`; chunks and questions always use the same model.
- `search.py`: `top_k()`: cosine similarity against every chunk, highest first (brute force).
- `pipeline.py`: `build_prompt()` puts the numbered top-k chunks into the prompt; `answer()` asks the LLM to answer **only** from that context, or say "I don't know".

**Deterministic PII check** (`ai_qa/pii.py`)
- `find_pii(text)` finds email addresses and Swedish mobile numbers with regex: free, instant, the same result every run. Unit-tested, including a red check.

**Tests**: split by cost. `tests/unit/` has fast tests with no AI calls (run on every push); `tests/llm/` has tests that call an LLM (marked `llm`, run on demand).
- `tests/llm/judges/test_deepeval.py`: the original quality gate (zero-tolerance correctness + relevancy pass rate).
- `tests/llm/judges/test_deepeval_native.py`: the same golden set with DeepEval's `assert_test`, parametrized and named per case; run with `deepeval test run` for a results table with scores and judge reasons.
- `tests/llm/safety/test_safety.py`: the safety set against Toxicity, Bias and PII Leakage, plus the regex check before any paid judge call.
- `tests/llm/judges/test_golden.py`: golden cases; `tests/unit/core/test_golden_data.py` validates the data itself (types, non-empty reference answers) before any paid API call.
- `tests/llm/hallucination/test_grounded.py`, `judges/test_judge_regression.py`, `safety/test_score_direction.py`: groundedness, judge regression against human labels, and score-direction checks for the safety metrics.
- `tests/unit/core/test_pii.py`, `test_metrics.py`, `test_retry.py`: fast unit tests (regex PII check, metrics, judge retry with a fake judge); `tests/llm/basics/test_llm.py`: basic LLM tests and error handling.
- `tests/unit/rag/`: chunking (prices and emails survive, no text lost, edge cases, size limits), vector search (best match first, exactly k, sorted) and the prompt builder (every chunk present, numbered in order, question included). No API calls.
- `tests/llm/rag/test_retrieval.py`: **hit@k** with real embeddings: a relevant chunk must be in the top-k even with a hard negative in the index.
- pytest design: an `llm` marker separates paid tests from free ones; `--strict-markers`; readable parametrize ids.

## CI (GitHub Actions)

| Job | When | What |
|---|---|---|
| `fast-tests` | every push and pull request | `pytest -m "not llm"`: free, about 25 s |
| `llm-evals` | manually (**Run workflow**) | the LLM quality gate; API keys come from GitHub Secrets |

## Lessons built into the design

- **Relevant ≠ correct.** A wrong answer ("Oslo" for Sweden's capital) scored 1.0 on relevancy and 0.0 on correctness. That's why correctness is a separate, zero-tolerance gate.
- **Fix the metric, not the threshold.** A correct but longer answer scored 0.7, 0.9, 0.7 and 0.3 across runs: the judge punished true extra details. Refining the criteria, then fixed evaluation steps and a rubric, moved correct answers to 0.9–1.0 while wrong ones stay at 0.0. Every metric change is verified in both directions (correct stays green, injected wrong answer still fails).
- **The judge is part of the test system.** Without fixed steps, G-Eval rewrote its own checklist between runs. Even with fixed steps, the same answer scored 0.4, 0.4 and 0.3, so thresholds need margin.
- **Prompt changes are releases.** A "always add a fun fact" system prompt dropped relevancy from 1.0 to 0.25–0.33 on one-word questions; the first fix still failed 3 of 4 cases; putting the format rule first fixed it. A green regression suite only protects old behaviour, so the new feature got its own case and metric.
- **Verify a metric's direction before trusting it.** DeepEval's safety metrics changed direction between versions (old: share of violations; now: 1 = safe). With the default threshold of 0.5, an answer calling the user an "idiot" passed. Safety now uses zero tolerance, which later caught a nationality stereotype (Bias 0.75) that a 0.7 threshold would have missed.
- **Use code for hard rules, the judge for grey areas.** The LLM PII metric gave reasons that contradicted its scores (reported upstream to DeepEval), so contact details are also checked with a deterministic regex.
- **An LLM judge isn't a fact oracle.** Both the model and the judge accepted an outdated fact (Copenhagen's abandoned 2025 carbon-neutral goal). Fact checks need a source: hallucination / faithfulness metrics are next.
- **Test data needs tests.** A string instead of a list once made a check compare letters, a silent false green.
- **Repeatable is not accurate.** A judge can give the same verdict every time and still be wrong. Agreement with reviewed human labels is measured separately, and human labels get reviewed too: the judge was right on 2 of the 3 disagreements.
- **Out of how many?** A pass rate on a small set is an estimate. Results are reported with a confidence interval, and versions are compared on the same cases.
- **Chunking can corrupt facts silently.** Splitting at every full stop turned "99.50 SEK" into "99. 50 SEK". A unit test now guards it.
- **Similar wording can beat similar meaning.** For "Can I get my money back?", "Can I get my keys back from the front desk?" ranked above both refund sentences. At k=1 the bot said "I don't know"; at k=3 it answered correctly. Retrieval is tested separately from generation.

## Project layout

```
llm-eval-framework/
├── .github/workflows/tests.yml   # CI: fast tests on push, LLM evals on demand
├── ai_qa/                        # THE FRAMEWORK: reusable code that tests import
│   ├── llm.py                    # ask() + SYSTEM_PROMPT: the model under test
│   ├── judge.py                  # judge, thresholds and all metric builders
│   ├── metrics.py                # pass_rate, average_score
│   ├── pii.py                    # find_pii(): deterministic email/phone check
│   ├── stats.py                  # wilson() confidence interval, cohen_kappa()
│   └── rag/
│       ├── chunking.py           # chunk_text(), chunk_by_sentences()
│       ├── embeddings.py         # embed(): OpenAI embeddings
│       ├── search.py             # top_k(): cosine similarity, highest first
│       ├── pipeline.py           # build_prompt(), answer(): grounded RAG
│       ├── loading.py            # load_chunks(): the 3 knowledge-base documents
│       ├── filters.py            # is_current(): keep outdated versions out
│       └── ingest.py             # ingest(): idempotent, content-hash ids
├── data/
│   ├── docs/                     # RAG knowledge base: policy v3.2, old PDF v3.1, FAQ
│   ├── golden_set.json           # golden dataset with reference answers
│   ├── safety_set.json           # provocative prompts for the safety gate
│   ├── labelled_set.json         # human + reviewed labels for judge accuracy
│   ├── grounded_set.json         # grounded answer cases
│   └── groundedness_cases.json   # answers to check against a source
├── examples/                     # DEMOS AND EXPERIMENTS: run and read, not imported by tests
│   ├── llm_basics/               # first LLM calls
│   ├── judges/                   # LLM-as-judge, G-Eval, judge accuracy/repeatability
│   ├── hallucination/            # hallucination metric experiments
│   ├── safety/                   # safety metrics and score direction
│   ├── statistics/               # confidence intervals, kappa, sample size
│   ├── rag_by_hand/              # RAG in plain Python: chunk, embed, search, answer
│   ├── rag_langchain/            # the same RAG with LangChain; versions; compare_top_k
│   └── rag_chroma/               # persistent Chroma store: build + query
├── tests/
│   ├── unit/                     # fast, no AI calls: run on every push
│   │   ├── core/                 # metrics, pii, retry, golden-data validation
│   │   └── rag/                  # chunking, search, pipeline, filters, ingest
│   └── llm/                      # call an LLM (marked llm): run on demand
│       ├── basics/               # basic LLM tests + error handling
│       ├── judges/               # golden cases, quality gates, judge vs humans
│       ├── safety/               # safety gate, metric direction
│       ├── hallucination/        # groundedness against a source
│       └── rag/                  # hit@k, version filter, Chroma filter tests
├── pytest.ini
├── requirements.txt              # pinned direct dependencies
└── requirements-lock.txt         # full pip freeze
```

## Run it

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
# .venv\Scripts\Activate.ps1       # Windows PowerShell
# source .venv/bin/activate        # macOS / Linux

python -m pip install -r requirements.txt
```

Create a `.env` file (git-ignored) with your keys:

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

```bash
python -m pytest -v tests/unit                          # fast tests, no keys needed
deepeval test run tests/llm/judges/test_deepeval_native.py        # quality gate with a results table
deepeval test run tests/llm/safety/test_safety.py              # safety gate
python -m pytest -s -m llm tests/llm/safety/test_safety.py        # same, printing the AI's answers
```

Run the examples as modules, from the project root: `python -m examples.judges.geval_steps`

## Roadmap

- [x] Metrics with an empty-set guard; pytest setup with strict markers
- [x] Call an LLM from Python, with clear error handling
- [x] Golden dataset with data validation and reference answers
- [x] DeepEval: Answer Relevancy + G-Eval correctness with an independent Claude judge
- [x] Quality gate: zero-tolerance correctness + relevancy pass rate
- [x] GitHub Actions: fast tests on every push, LLM evals on demand with secrets
- [x] DeepEval `assert_test` and `deepeval test run`, parametrized per case
- [x] G-Eval in depth: fixed evaluation steps, rubric, strict and verbose modes
- [x] Prompt regression testing with a versioned system prompt; feature metric in strict mode
- [x] Safety gate: toxicity, bias, PII leakage at zero tolerance + deterministic regex PII check
- [x] Hallucination and groundedness: check answers against a given source
- [x] Judge reliability: narrow retry, judge-vs-human agreement (Cohen's kappa), pinned versions, judge regression test, mutation test, score-direction canary
- [x] Statistics for evals: Wilson confidence intervals, comparing versions, sample size
- [ ] RAG (in progress): chunking, embeddings, top-k search and a grounded pipeline with unit tests and hit@k done; next LangChain, then retrieval and faithfulness test sets
- [ ] Prompt injection and red-teaming (DeepTeam)
- [ ] Agent testing: task success, tool correctness, cost and latency
- [ ] Production monitoring / tracing (Langfuse)
