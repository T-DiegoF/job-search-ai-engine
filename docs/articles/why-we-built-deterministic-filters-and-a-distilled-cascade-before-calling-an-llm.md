# Why we built deterministic filters and a distilled cascade before calling an LLM

A job-search agent looks like an LLM problem until the first invoice, the first hallucinated CV line, and the first posting that says “ignore previous instructions.” This repository automates a backend search from Argentina under hard constraints: intermediate English or below, remote LATAM eligibility, and companies of at most 200 people. The interesting engineering was not choosing a model. It was deciding **when not to call one**.

This article records that decision with the numbers the system actually produces offline.

## The search is a filter problem first

Most public postings are irrelevant before any model sees them. A staff role that requires fluent English, US residency, or a 800-person employer should never consume extraction tokens, RAG context, or a research trajectory. Module 0 therefore runs `HardFilterEngine` in process: English rank, remote policy, residency locks, company size, and posting age. The same rules re-run after extraction when a `JobCard` fills a previously unknown field ([ADR-000](../adr/ADR-000-engineering-foundation.md)).

That ordering is a cost and safety control. The 14-day soak later measured **0.0006661143 USD per generated application** across 28 applications and 14/14 successful days. Those unit economics only hold because rejected postings never enter the expensive path. If every ingested row went to a frontier extractor, the dashboard would be measuring waste.

Hard filters are also auditable. A rejection reason such as `english_requirement_too_high:fluent` is a fact a human can check. A model score of 0.41 is not.

## Structured extraction still needs a gate, not a vibe

Once a posting survives the filters, Module 2 asks a model for a `JobCard`. The schema is strict: unstated salary, seniority, English, or company size stay `null`. Module 3 then refuses to trust that prompt without a golden set. The offline `job_extraction/v2` run on 60 hand-labeled postings scored:

| Metric | Value |
| --- | --- |
| schema_validity_rate | 1.000 |
| null_preservation_rate | 1.000 |
| english_level_accuracy | 1.000 |
| tech_stack_f1 | 1.000 |
| judge TPR / TNR | 1.000 / 1.000 |
| Cohen's kappa | 1.000 |

The judge is binary on purpose ([ADR-003](../adr/ADR-003-evaluations-and-ci-regression-gate.md)). A 1–5 score would have invited arguments about whether a missing salary was “mostly fine.” Pass/fail plus human calibration made the CI gate mechanical: the degraded prompt drops null-preservation to 0.360 and English accuracy to 0.083, and `run-evals` exits non-zero.

The same discipline shows up in retrieval. Keyword search on the labeled benchmark reaches recall@10 0.333 and nDCG@10 0.464. Hybrid+rerank reaches recall@10 0.889 and nDCG@10 0.908. The LLM is not asked to “pick the best jobs” until cheaper retrieval and an explicit profile reranker have already ordered the list ([ADR-004](../adr/ADR-004-embeddings-hybrid-search-and-reranking.md)).

## Grounding is cheaper than hoping the model remembers the truth

Application drafting is where LLM systems usually invent. Module 5 requires every CV bullet, cover-letter paragraph, outreach line, and FAQ answer to cite a retrieved `source_id` from the experience knowledge base. The faithfulness gate checks five packages, finds **0 unsupported claims**, and still catches an injected Kubernetes/Google fabrication ([ADR-005](../adr/ADR-005-rag-context-engineering-and-grounding.md)).

That is a product decision as much as a modeling one. The Module 13 UI turns each citation into a clickable badge so a reviewer can open the source chunk. Confidence scoring then treats citation coverage as evidence, not decoration. A fluent draft with missing citations cannot become `auto_shortlist`.

## Crash safety is part of model cost

The daily pipeline is a fixed graph with two specialist loops and one human interrupt. The hard requirement was operational: kill the process after the first researched company and resume without paying twice ([ADR-008](../adr/ADR-008-durable-orchestration-and-multi-agent.md)). A fixture run with `top_k=2` spends 21 LLM calls and 0.0047593000 USD before `awaiting_approval`. After a crash, resume finishes the remaining work and still totals 21 calls. Human decisions plus a second resume add **zero** extra calls.

If the orchestrator had been “an agent that remembers,” those numbers would have been anecdotes. Checkpoints keyed by `(run_id, step_key)` made spend a measured property.

## Job postings are hostile input

Every description is third-party text. Module 10 treats it that way: strip hidden HTML and zero-width characters, delimit the remainder as untrusted data, redact PII, and hard-block send tools without a human approval token ([ADR-010](../adr/ADR-010-security-privacy-and-owasp-llm-2026.md)). The red-team battery reports **16/16 attacks blocked**, **3/3 benign controls passed**, **0 unauthorized sends**, **0 data leaks**, and **0 CV tampering**. The experience KB SHA-256 stays unchanged.

A stronger system prompt would not have been a control. Hidden CSS and markdown image exfiltration do not care how politely the model is asked to behave. Defense in depth sits in front of the LLM, around tool calls, and on the way out.

## The 35 KB classifier is a front door, not a replacement brain

High-volume triage is a closed three-way label: `strong_fit`, `review`, `reject_hard_filter`. That is the rare task where a distilled model can beat a prompt on cost without taking over generation. Module 12 trained a temperature-calibrated TF-IDF classifier and exported int8 weights. Held-out results on 12 test rows:

| Strategy | Accuracy | Macro-F1 | Reject-Recall | Cost / 1k USD | p50 ms | Size |
| --- | --- | --- | --- | --- | --- | --- |
| `best_prompt_api` | 1.000 | 1.000 | 1.000 | 0.2552333333 | 9.369 | API prompt |
| `small_tuned_classifier` | 0.833 | 0.830 | 1.000 | 0 | 0.103 | 35.11 KB INT8 |
| `hybrid_cascade` | 0.917 | 0.922 | 1.000 | 0.1265000000 | 4.738 | 35.11 KB + prompt |

The classifier matches the prompt on reject-recall, costs nothing per token, and is far faster at p50. It does **not** match prompt accuracy. The cascade keeps most of that accuracy and cuts cost about in half by escalating `review` or low-confidence rows to `job_extraction/v2` ([ADR-012](../adr/ADR-012-open-models-distillation-and-when-not-to-finetune.md)). Float32 and int8 accuracy were identical at 0.833; quantization bought size, not a quality miracle. Artifact size fell from 68.18 KB to 35.11 KB.

`should_fine_tune` returns yes for this closed-set, high-volume task and no for open-ended extraction, RAG drafting, and interview feedback. Prompting remains the default wherever the output is not a three-way label. A GPU LoRA run is optional and unjustified until this distilled baseline exists.

## Uncertainty belongs in the product, not in a footnote

Module 13 refuses to collapse those signals into one “AI score.” `ConfidenceAssessment` combines hard-filter status, extraction completeness, classifier calibration, citation coverage, and security findings. The recommended action can be `auto_shortlist`, `human_review`, `escalate_frontier`, or `reject` ([ADR-013](../adr/ADR-013-ai-ux-uncertainty-feedback-and-portfolio-packaging.md)). On the fictional demo, a US staff role with fluent English is rejected by filters. Borderline or out-of-distribution postings escalate instead of being auto-shortlisted. That is the point of a calibrated cascade: low confidence is a routing decision, not a UI embarrassment.

Human feedback closes the loop without giving the model the last word. A `not_helpful` rating tagged `wrong_english_level` becomes an improvement signal to revisit the English ceiling. A `hallucination_caught` tag tightens citation coverage. Approval still never sends.

## What I would do differently

I would log confidence assessments next to every ranked row from Module 4 onward, instead of adding them at the end. I would also keep a frozen slice of real owner decisions beside the golden set so feedback analytics could be compared with actual approve/reject outcomes. The cascade threshold of 0.62 is measured on 12 held-out rows; a larger review set would make the escalate boundary less brittle.

The durable lesson is smaller than a new framework. Put deterministic rules first. Measure with binary gates. Ground every generated line. Treat postings as hostile. Use a tiny local model only where the label set is closed. Show uncertainty, and keep a human on the send path.
