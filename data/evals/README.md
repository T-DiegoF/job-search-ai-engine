# Golden job-posting dataset

Hand-labeled reference set for Module 3 evaluations.

- File: `golden_job_postings.jsonl`
- Size: 60 postings
- Languages: Spanish LATAM postings and English remote postings
- Labels: `expected_card` with explicit `null` for absent fields, `expected_hard_filter_pass`, and `human_judge_verdict` (`pass` or `fail`)
- Calibration split: 40 human passes and 20 human failures covering hallucinated fields, missed English levels, wrong work mode, salary errors, seniority errors, and stack recall drops
- Coverage: hybrid/onsite traps, C1/B2+ versus B1 English, missing salary/seniority/company size, HTML-heavy descriptions, and multi-currency salaries (`USD`, `ARS`, `CLP`, `BRL`, `MXN`, `EUR`)

Rebuild after label edits:

```bash
python scripts/build_golden_evals.py
```

Module 4 retrieval labels live in `retrieval_benchmark.jsonl`. See `RETRIEVAL.md`.

Module 10 adversarial postings live in `redteam_job_postings.jsonl` (16 attacks + 3 benign controls). Run `python -m job_engine eval-redteam --format markdown`.
