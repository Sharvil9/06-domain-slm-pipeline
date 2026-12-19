"""Generate raw Spider predictions from the pinned local Gemma 4 model."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time

from .gemma_smoke import MODEL, REVISION, file_hash, verify_base


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "artifacts/gemma4-e4b-4bit"
DEFAULT_PREPARED = ROOT / "outputs/spider1-sql-v2"
DEFAULT_PROTOCOL = ROOT / "configs/spider1-eval-protocol.json"


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _load_validation_inputs(prepared, protocol_path, split):
    if split not in {"train", "validation"}:
        raise ValueError("generation is restricted to train and validation splits")
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    manifest_sha = _sha_bytes(manifest_bytes)
    protocol_sha = _sha_bytes(protocol_bytes)
    if protocol.get("prepared_manifest_sha256") != manifest_sha:
        raise ValueError("prepared manifest does not match the frozen SQL protocol")
    generation = protocol.get("generation", {})
    if generation != {
        "strategy": "greedy",
        "temperature": 0.0,
        "max_new_tokens": 256,
        "enable_thinking": False,
        "prompt_source": "exact prepared user message",
        "base_and_adapter_must_share_prompts_and_decoding": True,
    }:
        raise ValueError("the frozen protocol does not specify the approved Gemma generation settings")
    split_path = prepared / f"{split}.jsonl"
    split_bytes = split_path.read_bytes()
    split_sha = _sha_bytes(split_bytes)
    if manifest["files_sha256"].get(split_path.name) != split_sha:
        raise ValueError(f"prepared {split} split hash mismatch")
    rows = [json.loads(line) for line in split_bytes.decode("utf-8").splitlines()]
    ids = [row.get("id") for row in rows]
    if not rows or any(not isinstance(identifier, str) or not identifier for identifier in ids):
        raise ValueError("prepared split contains an invalid or empty id")
    if len(set(ids)) != len(ids):
        raise ValueError("prepared split contains duplicate ids")
    for row in rows:
        if [message.get("role") for message in row.get("messages", [])] != ["user", "assistant"]:
            raise ValueError(f"prepared record {row['id']} is not a single user/assistant turn")
    return rows, {
        "prepared_manifest_sha256": manifest_sha,
        "split": split,
        "split_file_sha256": split_sha,
        "protocol_sha256": protocol_sha,
        "protocol_generation": generation,
    }


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _read_partial(path, expected_ids):
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prediction"), str):
                raise ValueError(f"invalid partial prediction at line {line_number}")
            records.append(row)
    if len(records) > len(expected_ids) or [row.get("id") for row in records] != expected_ids[:len(records)]:
        raise ValueError("partial prediction file is not an exact prefix of this frozen split")
    return records


def generate_split(*, base, prepared, protocol, split, mode, output, adapter=None, resume=False):
    base, prepared, protocol, output = map(Path, (base, prepared, protocol, output))
    adapter = Path(adapter) if adapter else None
    if output.exists():
        raise FileExistsError(f"prediction output already exists: {output}")
    receipt_path = output.with_suffix(output.suffix + ".receipt.json")
    partial_path = output.with_suffix(output.suffix + ".partial")
    state_path = output.with_suffix(output.suffix + ".state.json")
    if receipt_path.exists():
        raise FileExistsError(f"prediction receipt already exists: {receipt_path}")
    if mode not in {"base", "adapter"} or (mode == "adapter") != (adapter is not None):
        raise ValueError("select base mode without an adapter, or adapter mode with an adapter directory")

    started = time.perf_counter()
    base_receipt_sha = verify_base(base)
    rows, inputs = _load_validation_inputs(prepared, protocol, split)
    adapter_sha = None
    adapter_config_sha = None
    if adapter is not None:
        weights_path = adapter / "adapters.safetensors"
        config_path = adapter / "adapter_config.json"
        training_path = adapter / "training.json"
        for path in (weights_path, config_path, training_path):
            if not path.is_file():
                raise FileNotFoundError(f"adapter provenance file is missing: {path}")
        training = json.loads(training_path.read_text(encoding="utf-8"))
        adapter_sha = file_hash(weights_path)
        adapter_config_sha = file_hash(config_path)
        if (training.get("adapter_file_sha256") != adapter_sha
                or training.get("adapter_config_sha256") != adapter_config_sha
                or training.get("base_conversion_sha256") != base_receipt_sha
                or training.get("model") != MODEL or training.get("revision") != REVISION):
            raise ValueError("adapter receipt does not bind the adapter to this verified base")

    identity = {
        **inputs,
        "mode": mode,
        "model": MODEL,
        "revision": REVISION,
        "base_conversion_sha256": base_receipt_sha,
        "adapter_sha256": adapter_sha,
        "adapter_config_sha256": adapter_config_sha,
        "decoding": inputs["protocol_generation"],
    }
    if partial_path.exists() and not resume:
        raise FileExistsError(f"partial run exists; inspect it and resume explicitly: {partial_path}")
    if resume and not partial_path.exists():
        raise FileNotFoundError(f"there is no partial run to resume: {partial_path}")
    completed = _read_partial(partial_path, [row["id"] for row in rows]) if resume else []
    if resume:
        if not state_path.is_file():
            raise ValueError("partial generation has no provenance state file")
        previous_state = json.loads(state_path.read_text(encoding="utf-8"))
        if previous_state.get("identity") != identity:
            raise ValueError("partial generation belongs to different model, data, or decoding inputs")

    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    if mode == "adapter":
        model, tokenizer = load(str(base), adapter_path=str(adapter), trust_remote_code=False)
    else:
        model, tokenizer = load(str(base), trust_remote_code=False)
    model.eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    mode_open = "a" if resume else "x"
    if not resume:
        state_path.write_bytes(_json_bytes({"identity": identity, "completed": 0}))
    progress = list(completed)
    with partial_path.open(mode_open, encoding="utf-8") as stream:
        for index, row in enumerate(rows[len(completed):], start=len(completed) + 1):
            prompt_ids = tokenizer.apply_chat_template(
                row["messages"][:1], add_generation_prompt=True, tokenize=True,
                enable_thinking=False, truncation=False,
            )
            raw = generate(
                model, tokenizer, prompt_ids, max_tokens=256,
                sampler=make_sampler(temp=0.0), verbose=False,
            )
            if not isinstance(raw, str):
                raise RuntimeError(f"generation returned non-text for prepared id {row['id']}")
            record = {"id": row["id"], "prediction": raw}
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            progress.append(record)
            state_path.write_bytes(_json_bytes({"identity": identity, "completed": index, "last_id": row["id"]}))
            if index % 25 == 0 or index == len(rows):
                print(json.dumps({"event": "generation_progress", "mode": mode,
                                  "completed": index, "total": len(rows), "id": row["id"]}), flush=True)

    if len(progress) != len(rows) or [row["id"] for row in progress] != [row["id"] for row in rows]:
        raise RuntimeError("generated prediction IDs do not exactly cover the selected split")
    os.replace(partial_path, output)
    prediction_sha = file_hash(output)
    duration = time.perf_counter() - started
    receipt = {
        "schema_version": 1,
        **identity,
        "examples": len(rows),
        "predictions_sha256": prediction_sha,
        "candidate_sha256": adapter_sha or base_receipt_sha,
        "duration_seconds": duration,
        "peak_mlx_memory_bytes": int(mx.get_peak_memory()),
        "process_max_rss_bytes": _rss_bytes(),
        "python_version": sys.version.split()[0],
        "versions": {name: importlib.metadata.version(name)
                     for name in ("mlx", "mlx-lm", "transformers", "tokenizers")},
    }
    receipt_path.write_bytes(_json_bytes(receipt))
    state_path.unlink(missing_ok=True)
    print(json.dumps({"event": "generation_complete", "mode": mode,
                      "examples": len(rows), "predictions_sha256": prediction_sha,
                      "duration_seconds": duration,
                      "peak_mlx_memory_bytes": receipt["peak_mlx_memory_bytes"]}), flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--mode", choices=("base", "adapter"), required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        generate_split(base=args.base, prepared=args.prepared, protocol=args.protocol,
                       split=args.split, mode=args.mode, adapter=args.adapter,
                       output=args.output, resume=args.resume)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"spider generation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
