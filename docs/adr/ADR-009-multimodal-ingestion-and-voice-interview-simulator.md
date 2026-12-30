# ADR-009: Multimodal Job-Posting Ingestion and Voice Interview Simulator

- Status: Accepted
- Date: 2026-12-30
- Module: 9

## Context

Modules 0–8 ingest structured board payloads, extract job cards, rank, draft, research, expose MCP, and run a durable daily pipeline. The syllabus next asks for two capabilities that the earlier connectors cannot cover:

1. Job postings that arrive as PDFs or screenshots rather than JSON APIs.
2. A voice interview simulator grounded in a real posting, with structured feedback.

The done-when criterion is operational: complete a simulated interview based on a real job posting and receive structured, actionable feedback.

## Decision

### Native PDF text first, vision/OCR only when needed

`DocumentIngestor` inspects magic bytes, enforces size limits, and then chooses an extraction mode:

- `pdf_text` when a PDF already contains extractable text operators.
- `vision_ocr` when a PDF is scanned/empty, or when the input is a PNG/JPEG/WEBP screenshot.

Native text is cheaper and more faithful than OCR. Vision is the fallback, not the default. Every vision call records detail tier (`low` vs `high`), estimated image tokens, USD cost, and latency on the Module 1 telemetry ledger as `task_name="multimodal_vision"`.

Low detail uses a fixed image-token budget. High detail tiles the image at 512 px and costs more. The default CLI/API tier is `low` because job-posting screenshots are usually readable without high-resolution tiles.

The extracted text becomes a normalized `JobPosting` with `source="multimodal_pdf"` or `source="multimodal_image"`. That record then runs through the existing `HardFilterEngine` and Module 2 `JobCardExtractor`. Multimodal ingest does not invent a second extraction schema.

### OCR versus native multimodal models

| Approach | Strength | Cost / failure mode | Module 9 choice |
| --- | --- | --- | --- |
| Classical OCR | Cheap, local, good on clean scans | Weak on layout, stamps, and screenshots | Not a separate dependency; used only as the conceptual fallback name |
| Native multimodal vision | Reads layout, screenshots, and mixed PDF pages | Token cost grows with resolution; can hallucinate missing fields | Used when native PDF text is absent |
| Native PDF text extraction | Zero vision spend, exact copy of embedded text | Fails on image-only PDFs | Default path for text PDFs |

The repository keeps a `VisionProvider` protocol so a live OpenAI-compatible multimodal model and a deterministic `MockVisionProvider` can be swapped. CI never calls a network OCR or vision API.

### STT + LLM + TTS cascade versus native realtime speech-to-speech

The interview simulator uses a cascade:

1. TTS speaks the interviewer question as PCM WAV.
2. The candidate answers with text or WAV.
3. STT transcribes WAV answers.
4. `InstrumentedLLMClient` produces the next interviewer utterance.
5. After the last planned question, a second LLM call returns `InterviewFeedbackReport`.

A native realtime speech-to-speech model can reduce hop latency and handle barge-in inside one session. The cascade is the better fit here because:

- Each hop is measurable: `stt_latency_ms`, `llm_latency_ms`, `tts_latency_ms`, and total turn latency.
- Barge-in can be recorded explicitly (`interrupted`, `barge_in_at_ms`, `tts_truncated`) without a streaming voice runtime.
- CI can synthesize and parse real WAV bytes with the Python `wave`/`struct` modules.
- Cost stays attributable to audio minutes, TTS characters, and LLM tokens.

The trade-off is extra latency from three sequential calls. Module 9 accepts that cost in exchange for telemetry, offline tests, and provider swapping. A later realtime path can reuse the same session, rubric, and persistence model.

### Cost control

- Prefer `pdf_text` over vision.
- Default vision detail is `low`.
- STT is priced per audio minute; TTS is priced per spoken character.
- Interview sessions persist cumulative audio + LLM USD cost.
- Path and session identifiers are validated with `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`, resolved, and confined with `is_relative_to` before any file read.

## Consequences

- A text PDF fixture produces a `JobPosting` and `JobCard` with zero vision spend.
- A scanned PDF or PNG fixture records `extraction_mode="vision_ocr"` and a non-zero vision cost.
- The Module 9 done-when test completes a multi-turn WAV interview against that posting and stores an `InterviewFeedbackReport` with grounded KB citations, per-turn latency, and hiring signal.
- Module 10 can treat multimodal posting text as untrusted third-party input, the same way API descriptions are treated today.
