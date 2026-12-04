# Rebuild plan

- [x] Bootstrap an independent repository, document safe exclusions, run checks, and push the first commit.
- [x] Implement and test a configuration-driven synthetic JSONL preparation slice with deterministic split receipts; push the milestone.
- [x] Record the intended architecture, recovered model selection, and the current environment limitation.
- [x] Persist a project-specific execution brief and add a non-invasive MLX/Metal environment preflight; validate on the current Linux executor.
- [x] Add a synthetic Text-to-SQL preparation slice with database-level splits and bounded read-only reference-query checks.
- [x] Restore the GitHub history on the Apple M5 Mac, run all 14 preparation and preflight regression checks, run both preparation demonstrations, and verify the pinned isolated Python 3.12 environment can access Metal.
- [x] Verify the pinned Gemma 4 E4B backend on the M5 with text-only 4-bit conversion, two assistant-masked LoRA optimizer steps, adapter changes with unchanged frozen weights, and fresh-process adapter reload and generation. Preserve [conversion](evidence/gemma4-e4b-m5/conversion.json), [training](evidence/gemma4-e4b-m5/training.json), and [inference](evidence/gemma4-e4b-m5/inference.json) receipts.
- [ ] Prepare Spider with verified provenance, database-level separation, validated references, and bounded read-only SQLite execution. Freeze evaluation and gate criteria before candidate results.
- [ ] Run one complete adapter experiment, compare it with the original base under matched validation conditions, and preserve honest results.
- [ ] Add only the tracking, approval, registration, and explicit skill selection needed to reproduce and serve verified adapters. Evaluate a frozen release candidate once on an untouched final test set.
- [ ] Reconstruct a separate historical banking benchmark and later a second skill adapter only after the first flagship workflow is verified.

Each meaningful milestone requires appropriate checks, `git status`, a descriptive commit, and a push.
