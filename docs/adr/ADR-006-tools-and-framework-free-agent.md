# ADR-006: Tools and a Framework-Free Company Research Agent

- Status: Accepted
- Date: 2026-12-30
- Module: 6

## Context

Modules 0–5 ingest postings, extract cards, fail CI on regressions, rank jobs, and draft cited applications. The next syllabus step is company research: before the owner decides whether to apply, the system should gather public facts about the employer and write a cited report.

The syllabus is explicit that Module 6 builds the agent loop **without** an external agent framework. LangGraph and similar orchestrators arrive in Module 8, after the portfolio can show what those frameworks actually abstract: tool schemas, planning, reason-and-act, step and cost limits, human approval, and trajectory evaluation.

A product enhancement lands in the same module. The report should surface public hiring contacts and careers channels with verified source URLs. The agent must never invent a recruiter name, email, or handle.

## Decision

### Typed tools before a framework

`Tool` is a small generic wrapper around a Pydantic input model, a Pydantic output model, a `read_only` flag, JSON Schema export, and timed execution with error capture. A `ToolRegistry` looks tools up by name and refuses any `read_only=False` tool unless a human-approval hook or explicit allow-list says otherwise.

Four read-only research tools sit on a pluggable `ResearchDataSource`:

- `fetch_company_overview`
- `fetch_company_engineering_signals`
- `check_company_size_and_funding`
- `find_public_hiring_contacts`

CI and fixture CLI runs use `FixtureResearchDataSource`. Live mode uses public HTTP (Wikipedia summaries and GitHub organization metadata) and returns not-found instead of guessing. Hiring-contact lookup never fabricates a person or inbox.

### Workflow versus agent

A fixed workflow would always call the same four tools in the same order. That is enough for a well-documented company, but it hides the control loop that later modules need: the model chooses the next action, the runtime enforces policy, and the trajectory becomes the eval artifact.

Module 6 therefore uses an explicit plan-and-act loop:

1. Plan which tools to call.
2. Reason about the next action.
3. Invoke a tool through the registry.
4. Repeat until the model finishes or a guardrail stops the run.
5. Synthesize a cited `CompanyResearchReport`.

Every LLM call goes through Module 1's `InstrumentedLLMClient` with `task_name="company_research"`. There is no LangChain, LangGraph, or vendor agent SDK in this module.

### Budget, step, and approval guardrails

Before each step the agent checks `max_steps` and cumulative `InstrumentedLLMClient` cost against `max_cost_usd`. When either limit is reached, the loop stops and still emits a best-effort cited report with `stop_reason` set to `max_steps_reached` or `max_cost_reached`.

Write tools stay behind a human-approval gate. The four research tools are read-only, so a research run does not need approval. The gate exists so Module 8 can reuse the same registry when a later tool would send mail or mutate state.

Missing data is a first-class result. If a tool returns `found=false`, or a facet such as funding or a public hiring contact is absent, the report records the gap in `missing_information` and leaves the field empty.

### Trajectory evaluation

`eval-trajectories` runs fixture scenarios for a well-documented company, a partially documented company, an unknown/stealth company, a tight step budget, and a tight cost budget. The Module 6 done-when gate requires:

- the agent terminates within `max_steps` and respects the cost check
- every factual citation URL was returned by a tool in the trajectory
- missing funding or hiring contacts appear in `missing_information` instead of being invented

## Consequences

- Module 8 can wrap this loop in a durable graph without rewriting tool contracts or the report schema.
- CI stays offline: fixture source, mock planner/actor/synthesizer, in-memory report store, and the trajectory gate.
- Public hiring contacts remain optional. An empty list plus an explicit gap is a successful research outcome.
