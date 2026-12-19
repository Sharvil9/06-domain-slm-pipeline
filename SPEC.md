# Rebuild specification

## Purpose

Build a reproducible pipeline for adapting a local language model to a narrow task using real parameter-efficient fine-tuning. Preparation, training, baseline and adapter evaluation, quality gates, experiment metadata, artifact registration, and local inference remain separate responsibilities.

The implementation covers the synthetic bootstrap examples, the official Spider 1.0 preparation slice, a frozen SQL evaluation protocol, a genuine Gemma backend proof, and the first Spider LoRA experiment runner. Experiment results are recorded in the status section below.

## Data and evaluation

The synthetic card-payment example exercises JSONL validation, normalized duplicate handling, deterministic label-stratified splits, and source fingerprints. The synthetic SQL fixture covers database-level splitting and bounded read-only reference validation.

The Spider slice is sourced from Yale's CC BY-SA 4.0 Spider 1.0 release and its released test partition. It selects 800 examples from author-provided `train_spider.json`, 300 from `dev.json`, and a private 400-example subset from released `test.json`. The 1,659 `train_others.json` examples are recorded but excluded from this Spider-authored subset because they combine six separately sourced datasets. Train, validation, and final database IDs are disjoint. Selected prompts preserve SQLite table DDL and the Spider primary/foreign-key annotations. Gold queries run only against bounded read-only SQLite snapshots.

The selected split covers 117/18/36 databases with 1,500 validated queries. Local complexity strata use SQL features and are not Spider's official hardness labels. Token lengths are measured with the verified Gemma tokenizer and no selected prompt or target is truncated. The manifest in `outputs/spider1-sql-v2/` hashes the archive, source files, selected databases, configuration, implementation, tokenizer files, and each split; the frozen evaluation protocol binds to that manifest SHA-256.

`configs/spider1-eval-protocol.json` freezes greedy matched base/adapter generation, strict SQL-only scoring, parse and bounded execution success, query-result correctness, Markdown-fence diagnostics, failure reporting, comparison tolerances, and paired quality gates before any candidate evaluation. Unordered results are multisets, preserving duplicate rows; top-level `ORDER BY` requires exact row sequence. NULL and integer comparisons are exact and finite floats use small relative/absolute tolerances. Tied ordering can produce a conservative false negative when equally sorted rows differ in output order. This local single-database subset score is not official Spider test-suite accuracy.

Final evaluation must wait until candidate selection is complete and both the candidate artifact and protocol hashes are fixed. The final split remains private and must not inform tuning.

## Model and backend

The checkpoint is `google/gemma-4-E4B-it` at revision `ee0ef6023621cff504d758262d4e04895a5af4a2`. MLX-LM converts the official checkpoint to a text model with 4-bit affine quantization and groups of 64. The backend smoke test applies rank-4 LoRA to quantized query projections in decoder layers 40 and 41, with scale 8. Each Adam step uses one synthetic example and supervises the SQL completion and its turn delimiter. The run verified two parameter updates, nonzero gradients, unchanged hashes for all 1,355 frozen tensors, and an adapter reload in a separate process. See the [execution receipts](evidence/gemma4-e4b-m5/).

The proof ran on an Apple M5 with 24 GiB unified memory, macOS 27.2.1, and CPython 3.12.13. The isolated environment used MLX and MLX-LM 0.32.2 with Metal. The previous Linux environment only covered portable checks. Earlier unrelated historical banking artifacts remain unavailable; the GitHub history and Project 06 evidence are preserved.

## First complete Text-to-SQL run

Start with the existing 4-bit affine base and MLX-LM's rank-8/scale-20 LoRA configuration on all linear modules in the final 16 of Gemma 4's 42 text layers. Use maximum sequence length 1,024, batch size 1, gradient accumulation 4, gradient checkpointing, learning rate `1e-5`, and three epochs over 800 training examples (about 600 updates at effective batch 4). Apply the exact assistant-only token boundaries verified in Spider preparation. Select using validation only.

<!-- spider-experiment:start -->
The recovered run completed 600 Adam updates over 2,400 microbatches. On the same 300 validation cases, strict SQL correctness was 1.3% for the base and 73.7% for the adapter; fence diagnostic correctness was 73.3% and 73.7%. The frozen quality gate passed. See [the compact receipt](evidence/spider1-text2sql/experiment.json). The private final split was not opened.
<!-- spider-experiment:end -->

## Acceptance requirements

- Before substantial training, load the pinned base on suitable hardware and perform a genuine optimizer run with assistant-only masks, finite loss, nonzero gradients, changed adapter parameters, and unchanged frozen base weights.
- Save the adapter and reload it in a fresh process with the exact base. Generate a real prediction and capture versions, hashes, duration, and memory usage.
- Compare base and adapter on identical prompts and decoding. Use validation for model selection. Do not treat loss as task quality.
- The frozen initial gates require at least 90% strict SQL-only output, 80% parse success, 80% bounded read-only execution success, and at least a 5 percentage-point paired result-correctness gain over base. These are local experiment gates, not Spider leaderboard thresholds.
- Evaluate the private final set only after candidate and protocol hashes are fixed. Record all diagnostic metrics and failures; do not tune from final results.
- Only integrity-verified artifacts may be registered for local inference. Each run identifies its configuration, dataset fingerprint, base revision, adapter hashes, metrics, and status.
