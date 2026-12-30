# ADR-003: Evaluations and CI Regression Gate

- Status: Accepted
- Date: 2026-12-30
- Module: 3

## Context

Modules 0–2 ingest postings, measure model calls, and extract validated job cards. Prompt wording and model choice will keep changing. Without a frozen reference set, a “better” prompt is an anecdote. The syllabus places evaluations before RAG and agents on purpose: later modules need a way to tell improvement from regression.

The done-when criterion is operational. A worse prompt must fail CI, and the LLM judge must be measured against human labels on both passes and failures.

## Decision

### Golden dataset before retrieval or agents

`data/evals/golden_job_postings.jsonl` holds 60 hand-labeled postings. Each row stores the raw `JobPosting`, a ground-truth `JobCard` with explicit `null` for absent fields, the expected hard-filter outcome, and a human judge verdict used for calibration. The set covers Spanish LATAM roles, English remote roles, hybrid and onsite traps, B1 versus B2+/C1 English, missing salary or seniority, HTML-heavy descriptions, and ARS/CLP/BRL/MXN/EUR/USD pay.

RAG, ranking, and agents can wait. If extraction silently invents a salary or drops a C1 requirement, every later module inherits the error.

### Code checks first, judge second

Deterministic checks run on every prediction:

- schema validity must stay at 100%
- null-preservation / anti-hallucination rate
- exact accuracy for `work_mode`, `english_level`, `seniority`, and salary when present
- `tech_stack_required` F1 and Jaccard
- hard-filter agreement
- latency and cost from Module 1 `InstrumentedLLMClient` telemetry

These checks catch objective failures without a model. The judge is reserved for the remaining faithfulness question: did this card stay true to the posting?

### Binary judge criteria and human calibration

`eval_judge/v1` returns structured `pass | fail` plus a rationale and failure category. Likert 1–5 scores are rejected because adjacent points are inconsistent and hide disagreement. Criteria are concrete: unstated fields stay empty, English level matches the stated CEFR bucket, work mode and seniority match, salary is not invented, and required stack items are present.

Calibration compares the judge with human labels on the same 60 cards, including 40 passes and 20 failures. Positive class is a human pass:

- TPR / sensitivity on passes
- TNR / specificity on failures
- precision, F1, confusion matrix, and Cohen's kappa

A judge that only looks accurate on passing cards is not trusted. Offline CI uses a deterministic judge that applies the same binary criteria so the gate stays reproducible without API keys. Live mode sends the same prompt through `InstrumentedLLMClient` with `task_name="eval_judge"`.

### CI regression gate

`run-evals` executes the 60-item suite against a registered prompt version in offline or live mode, writes a Markdown or JSON report, and exits non-zero when any floor is missed. Default floors include schema validity `1.0`, null-preservation `0.98`, and field accuracies at or above `0.90`. GitHub Actions runs the gate on every pull request with `job_extraction/v2`.

`job_extraction/degraded` is registered only in the eval registry so Module 2's `v1`/`v2` contract stays intact. The degraded prompt guesses missing salaries, drops English levels, and invents mid-level seniority. That prompt fails the gate, which is the Module 3 done-when proof.

`--compare job_extraction/v1 job_extraction/v2` prints side-by-side metrics so a prompt change can be accepted or rejected with numbers.

## Consequences

- Module 4 ranking can reuse the same labeled postings and hard-filter outcomes.
- Prompt or model changes that invent fields or miss English requirements fail CI instead of landing silently.
- Judge quality is reported as TPR, TNR, and kappa, not as an uncalibrated average score.
- Offline evals stay deterministic; live evals reuse the existing instrumented client and ledger.
