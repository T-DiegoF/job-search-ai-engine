# ADR-013: AI UX, Uncertainty, Feedback, and Portfolio Packaging

- Status: Accepted
- Date: 2026-12-30
- Module: 13

## Context

Modules 0–12 already ingest postings, extract cards, fail CI on regressions, rank jobs, draft cited applications, research companies, expose MCP, orchestrate a daily pipeline, read PDF/image postings, block prompt injection, run unattended, and triage with a distilled classifier. The syllabus capstone asks for a product a reviewer can understand in ten minutes: a simple UI, explicit uncertainty, a feedback loop, a README with architecture and metrics, a fictional demo, and a write-up of a hard decision.

A ranked list plus an approve button is not enough. Reviewers need to see **why** a posting is trusted, **which** experience supports a CV line, and **when** the system should abstain. They also need to try the system without API keys or real employer data.

## Decision

### Calibrated confidence, not a single match score

`assess_confidence` returns a `ConfidenceAssessment` with `level` (`high` | `medium` | `low`), a 0–1 `score`, human-readable `reasons`, and a `recommended_action`:

- `auto_shortlist` when filters passed, the card is complete, citations cover every generated line, security is clean, and the distilled classifier is confident
- `human_review` when the posting is plausible but evidence is incomplete
- `escalate_frontier` when the int8 classifier labels `review` or reports low confidence
- `reject` when hard filters fail or the sanitizer raises a high/critical finding

The score combines hard-filter status, extraction completeness, classifier calibration, RAG citation coverage, and security findings. The UI shows the level as a pill and the reasons in a tooltip and detail list. Hybrid match score stays visible; it is not treated as confidence.

### Provenance and human approval

Generated CV bullets, cover-letter paragraphs, outreach lines, and FAQ answers keep Module 5 citations. `/ui` renders each `source_id` as a clickable badge that reveals the retrieved chunk through `textContent`. Approve / Reject records a decision. The system never sends.

### Human feedback loop

`POST /feedback` stores `helpful` or `not_helpful` plus a reason tag (`wrong_english_level`, `bad_stack_match`, `great_cv_bullets`, `hallucination_caught`, `company_too_large`, `other`) and an optional note. Rows persist in `product_feedback` (`013_product_feedback.sql`) or memory. `GET /feedback/summary` returns approval rate, rejection-reason counts, and improvement signals such as “review the English-level ceiling” or “tighten citation coverage.” Feedback never mutates prompts automatically.

### Fictional demo with zero API keys

`seed_demo_workspace` loads five synthetic postings whose descriptions include `FICTIONAL DEMO DATA`. The seeder runs ingest, hard filters, extraction, hybrid ranking, company research, grounded drafts, confidence badges, the red-team battery, the 14-day soak, and the fine-tune benchmark. `POST /demo/seed` fills the running API. `python -m job_engine demo` prints the same `DemoSummary` offline.

### Portfolio packaging

The README is the front page: problem, Mermaid architecture for all 14 modules, measured scorecard, 60-second demo, PR #1–#14 roadmap, and ADR-000–ADR-013 index. The technical article records the decision to run deterministic filters and a distilled cascade before a frontier LLM call.

## Consequences

- `/ui` uses `createElement` and `textContent` only. Untrusted posting text never enters `innerHTML`.
- Auto-shortlist is a recommendation, not a send. Human approval remains mandatory.
- Demo data reuses the existing Andes Labs / Pampas Soft / Northstar Cloud research fixtures so cited company reports stay offline and labeled as synthetic in metadata and copy.
- Confidence can recommend `escalate_frontier` on demo postings when the distilled classifier is unsure. That is intended: the product abstains instead of inventing certainty.
