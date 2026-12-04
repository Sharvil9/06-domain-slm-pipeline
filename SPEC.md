# Rebuild specification

## Purpose

Build a reusable, configuration-driven pipeline for adapting a small language model to a narrow task using real parameter-efficient fine-tuning. Preparation, training, baseline and adapter evaluation, quality gates, experiment metadata, artifact registration, and local inference are separate responsibilities. The verified implementation covers preparation and a minimal backend proof.

## Initial data slice

The synthetic card-payment intent examples exercise JSONL ingestion, validation, normalized duplicate handling, label-stratified deterministic splits, and artifact fingerprints. The synthetic SQL fixture exercises database-level splitting and bounded reference validation. The backend smoke test uses two rows from its training split to verify Gemma's chat template, assistant-only supervision, and optimizer mechanics. The full experiment requires provenance-tracked Spider data and a held-out set of databases.

## Model and backend

The checkpoint is `google/gemma-4-E4B-it` at revision `ee0ef6023621cff504d758262d4e04895a5af4a2`. MLX-LM converts the official checkpoint to a text model with 4-bit affine quantization and groups of 64. The smoke test applies rank-4 LoRA to the quantized query projections of decoder layers 40 and 41, with scale 8. Each Adam step uses one synthetic example and supervises the SQL completion and its turn delimiter. Training used learning rate 0.0001 and seed 42. The run verified two parameter updates, unchanged hashes for all 1,355 frozen tensors, and a matching adapter after reload in a separate process. See the [execution receipts](evidence/gemma4-e4b-m5/).

The proof ran on an Apple M5 with 24 GiB unified memory, macOS 27.2.1, and CPython 3.12.13. The isolated environment used MLX and MLX-LM 0.32.2 with Metal. The previous Linux execution environment covered portable preparation checks. Earlier experiment artifacts and source remain unavailable.

## Acceptance requirements

- Before substantial training, load the pinned base on suitable hardware and perform at least two real optimizer steps with verified supervised-token masks, nonzero gradients, changed adapter parameters, and unchanged frozen base weights.
- Save and reload the adapter in a fresh process with the exact base, then generate and record an actual prediction. Capture versions, hashes, duration, and memory usage.
- Train on a provenance-tracked task dataset; compare baseline and adapter with identical validation prompts and decoding. Record meaningful task metrics and failures; do not treat training loss as task quality.
- Freeze deterministic quality criteria before inspecting candidate results. Preserve rejected runs and keep final test data untouched until the candidate and protocol are frozen.
- Only approved and integrity-verified adapters may be made available for local inference. Every run must identify its configuration, dataset fingerprint, base revision, adapter, metrics, and status.
