# Retrieval benchmark

Labeled set for Module 4 hybrid search evaluation.

- File: `retrieval_benchmark.jsonl`
- Query: NestJS / Node.js / TypeScript backend profile in English
- Labels: graded relevance `0 | 1 | 2 | 3` for the default candidate profile
- Coverage: exact stack matches, Spanish translations, semantic API/microservices/fintech postings with no stack-token overlap, and keyword traps that repeat query terms in QA, writing, frontend, support, and recruiting roles

Rebuild after label edits:

```bash
python scripts/build_retrieval_benchmark.py
```
