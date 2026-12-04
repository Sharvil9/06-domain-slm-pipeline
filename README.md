# Domain SLM Pipeline

A fresh rebuild of a configuration-driven pipeline for adapting small language models to domain tasks. The intended workflow covers dataset preparation, genuine parameter-efficient fine-tuning, matched baseline evaluation, quality gates, experiment records, and local inference.

This rebuild includes dataset preparation and a bounded Gemma 4 LoRA training smoke test. Previous experiment artifacts and their Git history were not recovered into this workspace.

## Requirements and checks

Python 3.11 or newer and `make` are required. No Python packages are required for the bootstrap.

```sh
make check
```

`make check` compiles the Python source and runs the test suite.

## Check model-runtime prerequisites

Before installing MLX or downloading model weights, run:

```sh
make doctor
```

The JSON report includes the current OS, architecture, CPU and memory limits, installed `mlx` and `mlx-lm` versions, and whether Apple Metal is available. `smoke_test_ready` is only an environment preflight; it does not load Gemma, prove training compatibility, or run inference. The command performs no network access and loads no model weights. On Linux or Intel macOS it reports the blocker while exiting successfully.

## Prepare the sample dataset

```sh
make demo
cat outputs/sample/manifest.json
```

The command reads `configs/sample.toml` and `data/sample.jsonl`, then writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `manifest.json` to `outputs/sample/`. The sample consists of 15 hand-written synthetic examples; it is not BANKING77 or a benchmark. Its test split is a demonstration fixture, not a final evaluation set.

For another experiment, supply a TOML configuration and a JSONL file containing string `text` and `label` fields. Dataset paths are relative to the configuration file. The output directory must not exist:

```sh
PYTHONPATH=src python3 -m domain_slm --config configs/sample.toml --output outputs/another-run
```

The command validates records and labels, removes normalized duplicates, rejects conflicting labels, and assigns each unique input to one deterministic, label-stratified split. The manifest records hashes, counts, and the seed. Prepared messages describe the desired task; model-specific chat templates and target-token masking must be applied and verified during the later training stage. Outputs are not model weights or evaluation results.

## Prepare Text-to-SQL examples

The Text-to-SQL slice uses a tiny project-authored synthetic fixture, with no external benchmark data:

```sh
make sql-demo
python3 -m json.tool outputs/text2sql-sample/manifest.json
```

It validates every reference query against its declared expected rows using a fresh in-memory SQLite database. SQLite authorizer rules allow reads from declared tables and deny writes, schema changes, attachment, and other actions; query execution has instruction, time, row, and output-size bounds. All examples from one database stay in one split. Outputs contain only the prompt, SQL target, and a hash of the expected result; they do not include expected rows. The manifest records provenance, source/configuration hashes, split database IDs, and reference-validation counts. This fixture is synthetic and is not a final evaluation set. The output directory must not already exist.

## Run the Gemma 4 backend smoke test

Use native Apple Silicon macOS, CPython 3.12, and `uv`. Allow disk space for
the official 16 GB download, MLX conversion, and caches. Run each model
command after the preceding one exits. Use new base and run directories for
a repeat.

```sh
UV_CACHE_DIR=.cache/uv uv venv --python 3.12 .venv-gemma4
UV_CACHE_DIR=.cache/uv uv pip sync --python .venv-gemma4/bin/python requirements-gemma-smoke.txt
make PYTHON=.venv-gemma4/bin/python doctor
make PYTHON=.venv-gemma4/bin/python sql-demo

revision=ee0ef6023621cff504d758262d4e04895a5af4a2
HF_HOME=.cache/huggingface HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  .venv-gemma4/bin/hf download google/gemma-4-E4B-it --revision "$revision" \
  --include='*.safetensors' --include='*.json' --include='*.jinja' --include='*.model'
snapshot=".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots/$revision"
base=artifacts/gemma4-e4b-4bit
run=outputs/gemma4-smoke
data=outputs/text2sql-sample/train.jsonl
export PYTHONPATH=src HF_HUB_OFFLINE=1
.venv-gemma4/bin/python -m domain_slm.gemma_smoke convert "$snapshot" "$base"
.venv-gemma4/bin/python -m domain_slm.gemma_smoke train "$base" "$data" "$run"
.venv-gemma4/bin/python -m domain_slm.gemma_smoke infer "$base" "$data" "$run"
```

Conversion checks the pinned checkpoint, tokenizer, chat template, and
configuration hashes before building the text-only 4-bit model. If the
Hub download fails during Xet reconstruction, retry with
`HF_HUB_DISABLE_XET=1`, or supply the verified files from the same revision
in a local snapshot directory named after the revision. Training uses two examples from
the synthetic SQL training split. It checks the chat-template token boundary,
runs two Adam updates, compares frozen tensor hashes, and saves an MLX-LM
adapter. The separate inference invocation verifies the model and adapter
hashes, reloads the adapter, and generates text from a training prompt.
The conversion, training, and inference commands each write a JSON receipt.
The generated text and training losses demonstrate backend mechanics.
Generalization and SQL accuracy require a separate benchmark.

The [M5 execution receipts](evidence/gemma4-e4b-m5/) record the checkpoint
and adapter hashes, two real Adam updates, identical frozen-parameter
hashes, and a fresh-process reload that generated the requested SQL inside
a Markdown fence. On macOS 27.2.1 with Python 3.12.13 and MLX/MLX-LM 0.32.2,
the measured MLX peaks were 10.39 GiB during conversion, 4.24 GiB during
training, and 4.04 GiB during inference.

## Layout

- `src/domain_slm/` — pipeline implementation.
- `tests/` — automated checks.
- `data/` — small, clearly identified sample data.
- `configs/` — task, input, and split configuration.
- `evidence/` — compact verification receipts.
- `outputs/` — local generated output, excluded from Git.
- `.github/workflows/` — basic continuous integration.

Large datasets, generated artifacts, model weights, credentials, and
virtual environments stay outside Git. See `AGENTS.md` for engineering constraints.

See [SPEC.md](SPEC.md) for the architecture and [PLAN.md](PLAN.md) for the verified rebuild milestones.
