# ADR-012: Open Models, Distillation, and When Not to Fine-Tune

- Status: Accepted
- Date: 2026-12-30
- Module: 12

## Context

Modules 0–11 already extract job cards with `job_extraction/v2`, fail CI on prompt regressions, rank postings, draft cited applications, and run unattended. High-volume first-pass triage does not need a frontier model for every posting. The syllabus asks for a small tuned classifier compared against the best prompt on **quality, cost, and latency**, plus a decision about when fine-tuning is worth it.

CI cannot download multi-gigabyte PyTorch or CUDA wheels. The reproducible path therefore trains a pure-Python distilled classifier, while shipping ready-to-run LoRA / QLoRA and local serving configs for a later GPU run.

## Decision

### Open models and local inference

`OpenModelLocalProvider` implements the Module 1 `LLMProvider` protocol against any OpenAI-compatible server: Ollama at `http://localhost:11434/v1` or vLLM at `http://localhost:8000/v1`. Quantization metadata covers `FP16`, `Q8_0`, `Q4_K_M`, and `AWQ`, with a VRAM and throughput estimator. Variable API token cost is `$0.00`. Optional amortized GPU cost is expressed per 1,000 requests. Local model ids are registered in the pricing catalog at zero token rates so `InstrumentedLLMClient` can wrap the adapter.

`configs/finetune/lora_job_classifier.yaml` is a PEFT/TRL/Axolotl QLoRA recipe for Qwen2.5-3B or Llama-3.2-3B. `configs/finetune/vllm_serve.yaml` and `configs/finetune/Modelfile` serve the same family locally.

### Distillation instead of a GPU fine-tune in CI

`prepare-finetune-data` builds deterministic, stratified `train` / `val` / `test` JSONL splits from the 60-item golden set. Teacher labels are `strong_fit`, `review`, and `reject_hard_filter`, aligned with Diego's search: English ceiling, LATAM remote, company size at most 200, and a Node.js / NestJS / TypeScript / Python / AWS backend stack. Split membership is assigned by SHA-256 posting hash, and leakage across splits is rejected.

The same pipeline exports chat-completion SFT JSONL for a future LoRA run and compact text records for the offline classifier.

`JobTriageClassifier` is a regularized multinomial logistic regression model over TF-IDF unigrams and bigrams. Training uses gradient descent, L2 regularization, and temperature calibration on the validation split. Weights export as float32 or int8 JSON. The held-out comparison showed identical 0.833 accuracy for float32 and int8, with artifact size falling from 68.18 KB to 35.11 KB.

`ModelRouter.triage_posting` can send high-volume first-pass triage to this classifier and escalate `review` or low-confidence rows.

### Head-to-head benchmark

`eval-finetune` trains on the train split and scores three strategies on the same 12-row held-out test split:

| Strategy | Accuracy | Macro-F1 | Reject-Recall | Cost / 1k USD | p50 ms | p95 ms | Size / Quantization |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `best_prompt_api` | 1.000 | 1.000 | 1.000 | 0.2552333333 | 9.196 | 11.881 | frontier-or-api-prompt / n/a |
| `small_tuned_classifier` | 0.833 | 0.830 | 1.000 | 0 | 0.106 | 0.180 | 35.11 KB / INT8 |
| `hybrid_cascade` | 0.917 | 0.922 | 1.000 | 0.1265000000 | 4.710 | 9.641 | 35.11 KB + job_extraction/v2 / INT8+API |

The distilled classifier matches the prompt on reject-recall, costs nothing per token, and is about 80× faster at p50. The hybrid cascade keeps most of the prompt's quality while cutting cost roughly in half by escalating only review or low-confidence postings.

### When not to fine-tune

`should_fine_tune(...)` keeps prompting and RAG when:

- the task is open-ended generation rather than closed-set triage
- labels or search criteria still change
- fewer than 50 labeled or distilled examples exist
- the tuned model misses the quality floor
- the best prompt already clears the floor and monthly volume does not repay training

Fine-tuning or distillation pays off for stable, high-volume closed-set classification when the small model holds quality and reduces cost or latency. On this dataset the helper returns **yes**: 60 labeled examples, classifier macro-F1 0.830, and a large cost and latency gap versus `job_extraction/v2`.

A full LoRA run is still optional. It is justified only after the distilled baseline is measured, the SFT splits exist, and a GPU is available. Prompting remains the right default for extraction, RAG drafting, and interview feedback, where the output is not a three-way label.

## Consequences

- CI stays on pure Python. No CUDA, bitsandbytes, or vLLM process is required for the Module 12 gate.
- The small classifier is a triage front door. Extraction, faithfulness, and application drafting still use the versioned prompts.
- Local serving is opt-in through `LLM_PROVIDER=ollama|vllm` and never starts a model server in tests.
