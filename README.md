# Domain SLM Pipeline

A fresh rebuild of a configuration-driven pipeline for adapting small language models to domain tasks. The intended workflow covers dataset preparation, genuine parameter-efficient fine-tuning, matched baseline evaluation, quality gates, experiment records, and local inference.

This rebuild includes synthetic preparation examples, official Spider 1.0 Text-to-SQL preparation, and a bounded Gemma 4 LoRA backend proof. The GitHub project history and backend receipts are preserved; the unrelated historical banking experiment artifacts were not recovered. No Spider fine-tuning run or task-quality result exists yet.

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

## Prepare the official Spider 1.0 subset

The [Yale Spider 1.0 page](https://yale-lily.github.io/spider) identifies the dataset version, CC BY-SA 4.0 terms, original citation, and the released test set. The pinned acquisition URL below is a revision-addressed mirror of Yale's Google Drive archive. Its [dataset card](https://huggingface.co/datasets/HAL-9001/spider-databases) records Yale provenance and the same archive SHA-256. The full archive hash and an independently retained official-source byte range were checked before extraction.

Download and verify the archive once:

```sh
set -eu
mkdir -p data/raw/spider1
test ! -e data/raw/spider1/spider_data.zip
curl --fail --location \
  --output data/raw/spider1/spider_data.zip.part \
  'https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip'
echo '00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b  data/raw/spider1/spider_data.zip.part' | shasum -a 256 -c -
mv data/raw/spider1/spider_data.zip.part data/raw/spider1/spider_data.zip
```

Using the verified `.venv-gemma4` Python from the backend proof, selectively extract and prepare the partitions:

```sh
make PYTHON=.venv-gemma4/bin/python spider-extract
make PYTHON=.venv-gemma4/bin/python spider-prepare
```

Both commands refuse to overwrite existing directories. For another prepared run, set a new path such as `make PYTHON=.venv-gemma4/bin/python SPIDER_OUTPUT=outputs/spider1-sql-v3 spider-prepare`.

The extractor checks the pinned archive, ZIP CRCs, expected official partition sizes, database isolation, member paths and extraction limits. It keeps only the 140 `train_spider` databases, 20 dev databases, 40 released-test databases, and required metadata. `train_others.json` contains 1,659 examples from six additional datasets cited separately by Spider's source README; it is recorded but left out of this Spider-authored subset. Raw data and extracted SQLite files stay under ignored `data/raw/`.

The preparation command uses the already-converted local tokenizer for `google/gemma-4-E4B-it` revision `ee0ef6023621cff504d758262d4e04895a5af4a2`; it does not load model weights or train. It selects 800 train, 300 validation, and 400 final examples by deterministic database/complexity round-robin. The resulting split databases are disjoint: 117 train, 18 validation, and 36 final. The subset contains basic, intermediate, advanced, and compound local SQL-feature strata; these labels are not the official Spider hardness labels. The train subset covers filtering (363), aggregation (284), joins (215), grouping (167), ordering (161), limits (93), distinct (67), set operations (54), and subqueries (103); operation counts overlap.

Every selected record preserves the source question and SQL, full SQLite table DDL, and Spider primary/foreign-key annotations. Reference SQL is checked with a bounded read-only connection. Selection excludes over-limit sequences instead of truncating them. Reproducible source IDs, file/database/config hashes, exclusion reasons, per-split metrics, tokenizer provenance, and preparation-code hashes are in the ignored run manifest and `exclusions.jsonl`.

The verified run is `outputs/spider1-sql-v2/`, with manifest SHA-256 `f9852c4627049a4b6a012a46a462db580d0675808d33e48b8706230e1df1cf45`. All 1,500 selected reference queries passed validation and an independent re-execution; the assistant-only Gemma token masks were rechecked on all 1,500. Independent checks found no cross-split database, exact-question, exact-SQL, SQL-shape, or near-question overlap. The 400-row final file is mode `0600` in a private output directory; do not inspect it for model selection.

Measured training sequence lengths are prompt p95 803, completion p95 74, total p95 861 tokens; the train maximum is 1,021 tokens. Validation and final maxima are 914 and 994 tokens. A 1,024-token maximum therefore retains every selected example without truncation. Exclusions are recorded per source record: token limit (184/43/60 for train/validation/final), bounded reference budget (5/6/5, covering time/step/result limits), one train SQLite execution error, 39 train cross-partition duplicate conflicts, and 10 within-database duplicate questions. Remaining examples are marked `selection_budget` because they fell outside the requested subset size.

### Frozen SQL evaluation protocol

[`configs/spider1-eval-protocol.json`](configs/spider1-eval-protocol.json), SHA-256 `ea33ce20a2d973bdbe4827acb7fc8f8ed6c199612bbe1784877f43614918e655`, binds to the prepared manifest above. Compare the base and adapter on identical prompts using greedy decoding, `enable_thinking=false`, and at most 256 generated tokens. The evaluator separately reports strict SQL-only output, parse success, execution success, query-result correctness, one-fence diagnostic correctness, and failure categories. Unordered rows are compared as multisets with duplicate counts; ordered references require exact row order; NULLs and integers compare exactly, and finite floats use the frozen tolerances. A tied `ORDER BY` may receive a conservative order-mismatch result if its tied rows are returned in another valid order.

Frozen candidate gates are at least 90% strict SQL-only outputs, 80% parse success, 80% read-only execution success, and a paired result-correctness gain of at least five percentage points over the unmodified base. Use validation for selection. Final evaluation requires an explicit candidate hash and protocol hash; evaluate it only after candidate selection is closed, and do not tune from the final result. `--database-root` is `data/raw/spider1/spider_data/database` for validation and `data/raw/spider1/spider_data/test_database` for final. This subset's SQLite execution score is not official Spider test-suite accuracy.

Predictions supplied to `sql_evaluate` are UTF-8 JSONL objects with the prepared `id` and the untouched raw decoded string in `prediction`. First score the base, then compare the adapter report with the base report:

```sh
PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.spider_generate \
  --mode base --split validation --output outputs/spider1-text2sql/base-validation.jsonl

PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.sql_evaluate \
  --prepared outputs/spider1-sql-v2 \
  --database-root data/raw/spider1/spider_data/database \
  --predictions outputs/spider1-text2sql/base-validation.jsonl \
  --protocol configs/spider1-eval-protocol.json \
  --candidate artifacts/gemma4-e4b-4bit/conversion.json \
  --candidate-sha256 9a0fde9bb13be9ffeab6aaeba39b4241b16bdfa605c13ee35acecbb38b6f5d25 \
  --output outputs/spider1-text2sql/base-validation-report.json

PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.spider_generate \
  --mode adapter --adapter outputs/spider1-text2sql-recovered --split validation \
  --output outputs/spider1-text2sql/adapter-validation.jsonl

PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.sql_evaluate \
  --prepared outputs/spider1-sql-v2 \
  --database-root data/raw/spider1/spider_data/database \
  --predictions outputs/spider1-text2sql/adapter-validation.jsonl \
  --protocol configs/spider1-eval-protocol.json \
  --candidate outputs/spider1-text2sql-recovered/adapters.safetensors \
  --candidate-sha256 "$(shasum -a 256 outputs/spider1-text2sql-recovered/adapters.safetensors | cut -d ' ' -f 1)" \
  --baseline-report outputs/spider1-text2sql/base-validation-report.json \
  --output outputs/spider1-text2sql/adapter-validation-report.json
```

Only after final candidate selection is closed, repeat for the private `final` partition with `--database-root data/raw/spider1/spider_data/test_database --split final --allow-final`, plus the frozen candidate file digest and the protocol file digest via `--candidate-sha256` and `--protocol-sha256`. The base report is scored once with the same command; the candidate report uses `--baseline-report` to produce the paired gate. Do not use these results to select another candidate.

### First complete LoRA run

The experiment uses the verified 4-bit affine base, rank-8/scale-20 LoRA across supported linear modules in the last 16 of 42 text layers, a 1,024-token maximum, batch size 1, accumulation 4, gradient checkpointing, and constant Adam learning rate `1e-5`. Three passes over 800 examples give 2,400 microbatches and 600 updates. The training audit checks every train and validation token sequence and assistant mask against both the native MLX-LM dataset and the Gemma template. The pilot uses the 16 longest training examples.

<!-- spider-experiment:start -->
The recovered run completed 600 Adam updates over 2,400 microbatches. On the same 300 validation cases, strict SQL correctness was 1.3% for the base and 73.7% for the adapter; fence diagnostic correctness was 73.3% and 73.7%. The frozen quality gate passed. See [the compact receipt](evidence/spider1-text2sql/experiment.json). The private final split was not opened.
<!-- spider-experiment:end -->

Use new output directories for each run. The original interrupted run is preserved. Recovery verifies replayed losses and the original adapter snapshots before continuing; it stops if they differ. A future interruption can resume from a complete `checkpoint-*` directory, including optimizer state. A fresh run does not need the interrupted artifacts:

```sh
PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.spider_train audit --audit outputs/new-mask-audit.json
PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.spider_recover --fresh \
  --audit outputs/new-mask-audit.json --run-dir outputs/spider1-text2sql-new
# To resume a stopped run, choose a new directory and its latest complete checkpoint:
PYTHONPATH=src .venv-gemma4/bin/python -m domain_slm.spider_recover --fresh \
  --audit outputs/new-mask-audit.json --resume-state outputs/spider1-text2sql-new/checkpoint-0000200 \
  --run-dir outputs/spider1-text2sql-new-resumed
```

For the original interrupted run, omit `--fresh` and supply `--source outputs/spider1-text2sql-full`. The default audit is `evidence/spider1-text2sql/mask-audit.json`; use that audit for the recorded recovery. `spider_finish` runs adapter generation and paired validation after a training PID exits with a valid receipt. It never opens the final split.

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
