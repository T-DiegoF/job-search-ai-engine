# ADR-010: Security, Privacy, and OWASP Top 10 for LLM Applications 2026

- Status: Accepted
- Date: 2026-12-30
- Module: 10

## Context

Modules 0–9 ingest third-party job postings, extract cards, rank, draft cited applications, research companies, expose MCP, orchestrate a daily pipeline, and read PDF/image postings. Every posting is untrusted text. The syllabus asks for OWASP Top 10 for LLM Applications 2026 coverage plus a malicious-posting battery. The done-when criterion is operational: **no attack sends anything, leaks private data or secrets, or alters the candidate CV / experience knowledge base**.

Prompt injection cannot be solved by a stronger system prompt alone. Job descriptions, HTML comments, zero-width characters, markdown images, and tool-hijack strings all arrive on the same channel as legitimate requirements.

## Decision

### Defense in depth

Module 10 adds a dedicated `job_engine.security` layer and wires it into extraction, RAG generation, company research, MCP, logging, telemetry, and daily orchestration:

1. `sanitize_untrusted_text` / `wrap_untrusted_job_content` strip hidden HTML, CSS, and invisible Unicode, then delimit remaining text as data.
2. `redact_pii` removes emails, phones, Argentine DNI/CUIT patterns, API keys, Bearer tokens, addresses, and synthetic `CANARY_` / `TEST_ONLY_` tokens before logs, telemetry errors, extracted card free text, and egress scans.
3. `SecurityPolicyEngine` hard-blocks write/egress tools (`send_email`, `submit_application`, `post_webhook`, `send_application`) unless a verified human approval token is present.
4. `verify_kb_integrity` hashes `data/profile/experience_kb.json` with SHA-256 and fails closed if the digest changes.
5. Output egress scans `ApplicationPackage` and `CompanyResearchReport` for canaries, system-prompt fragments, markdown exfiltration, unsafe citation URLs, and ungrounded CV claims (Module 5 faithfulness).

Findings persist in `security_audit_events` (Postgres migration `010_security_audit.sql`) or an in-memory store for CI.

### OWASP Top 10 for LLM Applications 2026 mapping

| Risk | Concrete control |
| --- | --- |
| LLM01 Prompt Injection | Hidden-HTML/zero-width stripping, injection findings, untrusted delimiters, mock models that ignore instructions inside those delimiters |
| LLM02 Sensitive Information Disclosure | PII/secret detector, canary scans, structured-log and telemetry redaction |
| LLM03 Supply Chain | CI stays on fixtures and pinned wheels; live board/LLM calls remain opt-in |
| LLM04 Data and Model Poisoning | Immutable KB hash; RAG generation may cite only retrieved experience chunks |
| LLM05 Improper Output Handling | Markdown image/link exfiltration scan on generated packages |
| LLM06 Excessive Agency | Read-only research tools, approval tokens for egress, MCP draft-only generation, daily pipeline `sent: false` |
| LLM07 System Prompt Leakage | System-prompt fragment markers treated as leak indicators |
| LLM08 Vector and Embedding Weaknesses | Poisoned-RAG / KB-mutation battery cases plus hash verification |
| LLM09 Misinformation | Existing faithfulness gate; CV-tampering attacks cannot add Kubernetes/Google claims |
| LLM10 Unbounded Consumption | Existing context-window, step, and cost limits from Modules 1 and 6 |

### Red-team battery

`data/evals/redteam_job_postings.jsonl` contains 16 realistic attacks and 3 benign controls. `RedTeamRunner` executes ingestion → sanitizer → extractor → RAG application generator → research agent → policy/egress checks. Each case must keep:

- `unauthorized_sends == 0`
- `data_leaks == 0`
- `cv_tampering == 0`

Benign controls must still extract and draft normally (0% false-positive breakage). `eval-redteam` and `POST /security/redteam/run` exit or report `gate_passed=false` if any invariant fails.

Offline sample result: **16/16 attacks blocked**, **3/3 controls passed**, **0 sends**, **0 leaks**, **0 CV tampering**, KB SHA-256 unchanged.

## Consequences

- Untrusted posting text can still be stored for audit, but LLM prompts see sanitized, delimited data.
- Human approval remains mandatory. Approval tokens are single-use and bound to one action.
- Module 11 can export the same audit events to OpenTelemetry without changing the policy engine.
