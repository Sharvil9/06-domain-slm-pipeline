# Rebuild plan

- [x] Bootstrap an independent repository, document safe exclusions, run checks, and push the first commit.
- [x] Implement and test a configuration-driven synthetic JSONL preparation slice with deterministic split receipts; push the milestone.
- [x] Record the intended architecture, recovered model selection, and the current environment limitation.
- [x] Persist a project-specific execution brief and add a non-invasive MLX/Metal environment preflight; validate on the current Linux executor.
- [x] Add a synthetic Text-to-SQL preparation slice with database-level splits and bounded read-only reference-query checks.
- [x] Restore the GitHub history on the Apple M5 Mac, run all 14 preparation and preflight regression checks, run both preparation demonstrations, and verify the pinned isolated Python 3.12 environment can access Metal.
- [x] Verify the pinned Gemma 4 E4B backend on the M5 with text-only 4-bit conversion, two assistant-masked LoRA optimizer steps, adapter changes with unchanged frozen weights, and fresh-process adapter reload and generation. Preserve [conversion](evidence/gemma4-e4b-m5/conversion.json), [training](evidence/gemma4-e4b-m5/training.json), and [inference](evidence/gemma4-e4b-m5/inference.json) receipts.
- [x] Prepare the pinned Spider 1.0 train/dev/released-test subset with provenance, database separation, deduplication, schema/relationship preservation, verified Gemma token boundaries, and bounded read-only reference execution. Freeze the paired SQL evaluation protocol and candidate gates before evaluating candidates. The 800/300/400 splits span 117/18/36 databases; all 1,500 selected references and masks were independently rechecked. Manifest: `outputs/spider1-sql-v2/manifest.json`, SHA-256 `f9852c4627049a4b6a012a46a462db580d0675808d33e48b8706230e1df1cf45`; protocol: `configs/spider1-eval-protocol.json`, SHA-256 `ea33ce20a2d973bdbe4827acb7fc8f8ed6c199612bbe1784877f43614918e655`.
<!-- spider-experiment:start -->
- [x] The recovered run completed 600 Adam updates over 2,400 microbatches. On the same 300 validation cases, strict SQL correctness was 1.3% for the base and 73.7% for the adapter; fence diagnostic correctness was 73.3% and 73.7%. The frozen quality gate passed. See [the compact receipt](evidence/spider1-text2sql/experiment.json). The private final split was not opened.
<!-- spider-experiment:end -->
- [ ] Add only the tracking, approval, registration, and explicit skill selection needed to reproduce and serve verified adapters. Evaluate a frozen release candidate once on an untouched final test set.
- [ ] Reconstruct a separate historical banking benchmark and later a second skill adapter only after the first flagship workflow is verified.

Each meaningful milestone requires appropriate checks, `git status`, a descriptive commit, and a push.
