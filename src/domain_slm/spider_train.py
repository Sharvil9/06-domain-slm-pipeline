"""Audited MLX-LM training path for the pinned Gemma 4 Spider subset."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import re
import subprocess
import struct
import sys
import time

from .gemma_smoke import (
    MODEL, REVISION, QUANTIZATION, file_hash, parameter_hash, verify_base,
)
from .spider_gemma import encode_record, load_tokenizer


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/gemma4-e4b-4bit"
PREPARED = ROOT / "outputs/spider1-sql-v2"
AUDIT = ROOT / "evidence/spider1-text2sql/mask-audit.json"
ADAPTER_CONFIG = {
    "fine_tune_type": "lora",
    "num_layers": 16,
    "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
}
TRAIN_CONFIG = {
    "model": MODEL,
    "revision": REVISION,
    "base_directory": str(BASE),
    "quantization": QUANTIZATION,
    "seed": 42,
    "optimizer": "Adam",
    "optimizer_arguments": {},
    "learning_rate": 1e-5,
    "learning_rate_schedule": "constant",
    "max_seq_length": 1024,
    "batch_size": 1,
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "mask_prompt": True,
    "enable_thinking": False,
    "supervised_suffix": "assistant SQL completion plus <turn|>\\n",
    "epochs": 3,
    "examples": 800,
    "micro_batch_iterations": 2400,
    "optimizer_updates": 600,
    "adapter": ADAPTER_CONFIG,
}


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _version(name):
    return importlib.metadata.version(name)


def _rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _system_memory_snapshot():
    result = {"platform": sys.platform}
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        result["total_bytes"] = int(os.sysconf("SC_PHYS_PAGES")) * page_size
        result["available_bytes"] = int(os.sysconf("SC_AVPHYS_PAGES")) * page_size
    except (ValueError, OSError, AttributeError):
        pass
    if sys.platform == "darwin":
        try:
            pressure = subprocess.run(
                ["/usr/bin/memory_pressure", "-Q"], capture_output=True,
                text=True, check=True, timeout=5,
            ).stdout
            match = re.search(r"free percentage:\s*(\d+)%", pressure)
            result["memory_pressure_free_percent"] = int(match.group(1)) if match else None
        except (OSError, subprocess.SubprocessError):
            result["memory_pressure_free_percent"] = None
    return result


def _read_training_rows(prepared):
    """Read and hash only train and validation. This function never opens final.jsonl."""
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    result = {}
    for split in ("train", "validation"):
        filename = f"{split}.jsonl"
        payload = (prepared / filename).read_bytes()
        digest = _sha_bytes(payload)
        if manifest["files_sha256"].get(filename) != digest:
            raise ValueError(f"prepared {split} file hash differs from the manifest")
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
        if len(rows) != manifest["splits"][split]["examples"]:
            raise ValueError(f"prepared {split} row count differs from the manifest")
        ids = [row.get("id") for row in rows]
        if not rows or any(not isinstance(identifier, str) or not identifier for identifier in ids):
            raise ValueError(f"invalid id in prepared {split} file")
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate id in prepared {split} file")
        result[split] = (rows, digest)
    return manifest_bytes, manifest, result


def audit_masking(*, base=BASE, prepared=PREPARED):
    """Check every train/validation ChatDataset token and assistant loss offset."""
    manifest_bytes, manifest, splits = _read_training_rows(Path(prepared))
    tokenizer, tokenizer_provenance = load_tokenizer(Path(base))
    from mlx_lm.tuner.datasets import ChatDataset
    from mlx_lm.utils import load_tokenizer as load_mlx_tokenizer
    mlx_tokenizer = load_mlx_tokenizer(str(base))

    split_results, all_tokens = {}, hashlib.sha256()
    for split in ("train", "validation"):
        rows, split_sha = splits[split]
        dataset = ChatDataset(rows, tokenizer, mask_prompt=True)
        offsets_checked = 0
        mlx_wrapper_checked = 0
        token_digest = hashlib.sha256()
        token_total = 0
        for index, row in enumerate(rows):
            expected, audit = encode_record(tokenizer, row)
            actual, offset = dataset.process(row)
            if actual != expected:
                raise ValueError(f"MLX-LM token IDs differ from Gemma audit for {split} id {row['id']}")
            if offset != audit["loss_start"] or offset >= len(actual):
                raise ValueError(f"MLX-LM assistant loss offset differs for {split} id {row['id']}")
            mlx_prefix = mlx_tokenizer.apply_chat_template(
                row["messages"][:1], add_generation_prompt=True, tokenize=True,
                enable_thinking=False, truncation=False,
            )
            mlx_full = mlx_tokenizer.apply_chat_template(
                row["messages"], add_generation_prompt=False, tokenize=True,
                enable_thinking=False, truncation=False,
            )
            if mlx_full != expected or mlx_prefix != actual[:offset]:
                raise ValueError(f"MLX-LM inference tokenizer differs from audited training boundary for {split} id {row['id']}")
            # default_loss supervises next-token indices 1..len(ids)-1, inclusive.
            supervised = sum(offset <= target_index <= len(actual) - 1
                             for target_index in range(1, len(actual)))
            expected_supervised = len(actual) - offset
            if supervised != expected_supervised or expected_supervised != audit["completion_tokens"]:
                raise ValueError(f"assistant mask count differs from the SQL suffix for {split} id {row['id']}")
            suffix = tokenizer.decode(
                actual[offset:], skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if suffix != row["messages"][-1]["content"] + "<turn|>\n":
                raise ValueError(f"supervised suffix omitted SQL text or turn delimiter for {split} id {row['id']}")
            token_digest.update(row["id"].encode("utf-8") + b"\0")
            token_digest.update(struct.pack("<II", offset, len(actual)))
            token_digest.update(struct.pack(f"<{len(actual)}I", *actual))
            offsets_checked += 1
            mlx_wrapper_checked += 1
            token_total += len(actual)
        digest = token_digest.hexdigest()
        all_tokens.update(split.encode() + b"\0" + bytes.fromhex(digest))
        split_results[split] = {
            "examples": len(rows),
            "split_sha256": split_sha,
            "token_ids_and_offsets_sha256": digest,
            "exact_token_sequences": len(rows),
            "exact_assistant_offsets": offsets_checked,
            "mlx_tokenizer_wrapper_exact_examples": mlx_wrapper_checked,
            "assistant_only_masks": offsets_checked,
            "supervised_turn_delimiter": "<turn|>\\n",
            "total_input_tokens": token_total,
            "max_sequence_tokens": max(len(encode_record(tokenizer, row)[0]) for row in rows),
            "truncations": 0,
        }
    return {
        "schema_version": 1,
        "status": "passed",
        "scope": "train_and_validation_only",
        "final_split_opened": False,
        "prepared_manifest_sha256": _sha_bytes(manifest_bytes),
        "prepared_manifest_declared_final_sha256": manifest["files_sha256"]["final.jsonl"],
        "tokenizer": tokenizer_provenance,
        "mlx_lm_version": _version("mlx-lm"),
        "dataset_adapter": "mlx_lm.tuner.datasets.ChatDataset(mask_prompt=True)",
        "loss_semantics": "default_loss next-token targets with inclusive offsets [prompt_tokens, sequence_tokens-1]",
        "aggregate_token_ids_and_offsets_sha256": all_tokens.hexdigest(),
        "splits": split_results,
    }


def _require_prior_audit(audit_path, current):
    audit_path = Path(audit_path)
    if not audit_path.is_file():
        raise FileNotFoundError(f"run the audit phase first: {audit_path}")
    stored = json.loads(audit_path.read_text(encoding="utf-8"))
    for key in ("status", "prepared_manifest_sha256", "aggregate_token_ids_and_offsets_sha256", "splits"):
        if stored.get(key) != current.get(key):
            raise ValueError("saved dataset audit differs from the freshly verified training inputs")
    if stored.get("status") != "passed" or stored.get("final_split_opened") is not False:
        raise ValueError("dataset audit is not a passing train/validation-only audit")


def _base_targets(model, nn):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear

    supported = (nn.Linear, nn.QuantizedLinear, SwitchLinear, QuantizedSwitchLinear,
                 nn.Embedding, nn.QuantizedEmbedding)
    first = len(model.layers) - ADAPTER_CONFIG["num_layers"]
    if len(model.layers) != 42 or first != 26:
        raise ValueError(f"expected 42 Gemma text layers, got {len(model.layers)}")
    modules = dict(model.named_modules())
    names_by_identity = {}
    for name, module in modules.items():
        names_by_identity.setdefault(id(module), name)
    targets = []
    for index in range(first, len(model.layers)):
        selected = []
        for local_name, module in model.layers[index].named_modules():
            if hasattr(module, "to_lora") or isinstance(module, supported):
                name = names_by_identity.get(id(module))
                if name is None:
                    raise ValueError(f"could not map layer {index} module {local_name} to the model parameter tree")
                selected.append((name, module))
        if not selected:
            raise ValueError(f"no MLX-LM supported LoRA modules found in text layer {index}")
        targets.extend(selected)
    if len({name for name, _ in targets}) != len(targets):
        raise ValueError("Gemma layer module inventory contains aliases; refusing an ambiguous adapter target set")
    return targets


def _attach_lora(model, mx):
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx.utils import tree_flatten

    import mlx.nn as nn
    model.freeze()
    base_targets = _base_targets(model, nn)
    linear_to_lora_layers(model, ADAPTER_CONFIG["num_layers"], ADAPTER_CONFIG["lora_parameters"])
    trainable = dict(tree_flatten(model.trainable_parameters()))
    expected = {f"{name}.{leaf}" for name, _ in base_targets for leaf in ("lora_a", "lora_b")}
    if set(trainable) != expected:
        raise ValueError(
            f"unexpected MLX-LM LoRA trainable parameter set: expected {len(expected)} tensors, got {len(trainable)}"
        )
    params = sum(value.size for value in trainable.values())
    mx.eval(model.trainable_parameters())
    model.train()
    return base_targets, trainable, params


def _frozen_parameters(model, trainable_names):
    from mlx.utils import tree_flatten
    return {key: value for key, value in tree_flatten(model.parameters()) if key not in trainable_names}


def _run_metadata(mx, start, base_sha, memory_before):
    return {
        "runtime": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "versions": {name: _version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers")},
        },
        "base_conversion_sha256": base_sha,
        "duration_seconds": time.perf_counter() - start,
        "peak_mlx_memory_bytes": int(mx.get_peak_memory()),
        "process_max_rss_bytes": _rss_bytes(),
        "system_memory_before": memory_before,
        "system_memory_after": _system_memory_snapshot(),
    }


def run_pilot(*, base, prepared, run_dir, audit_path):
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"pilot directory already exists; inspect it before retrying: {run_dir}")
    audit = audit_masking(base=base, prepared=prepared)
    _require_prior_audit(audit_path, audit)
    base_sha = verify_base(Path(base))
    manifest_bytes, manifest, splits = _read_training_rows(Path(prepared))
    rows = splits["train"][0]
    tok, _ = load_tokenizer(Path(base))
    # Use the 16 longest unique training prompts to stress the measured maximum context.
    selected = sorted(rows, key=lambda row: (-row["token_lengths"]["total_tokens"], row["id"]))[:16]
    if max(row["token_lengths"]["total_tokens"] for row in selected) > TRAIN_CONFIG["max_seq_length"]:
        raise ValueError("pilot example exceeds the frozen maximum sequence length")
    run_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm import load
    from mlx_lm.tuner.datasets import ChatDataset
    from mlx_lm.tuner.trainer import default_loss, grad_checkpoint

    mx.random.seed(42)
    np.random.seed(42)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    memory_before = _system_memory_snapshot()
    model, _ = load(str(base), trust_remote_code=False)
    targets, trainable, trainable_count = _attach_lora(model, mx)
    trainable_names = set(trainable)
    frozen_before = parameter_hash(mx, _frozen_parameters(model, trainable_names))
    adapter_before = parameter_hash(mx, trainable)
    grad_checkpoint(model.layers[0])
    dataset = ChatDataset(selected, tok, mask_prompt=True)
    loss_grad = nn.value_and_grad(model, default_loss)
    optimizer = optim.Adam(learning_rate=1e-5)
    accum, step_rows = None, []
    update_index = 0
    last_adapter_hash = adapter_before
    for iteration, row in enumerate(selected, 1):
        token_ids, loss_start = dataset.process(row)
        batch = mx.array([token_ids])
        lengths = mx.array([[loss_start, len(token_ids)]])
        (loss, tokens), gradients = loss_grad(model, batch, lengths)
        loss_value, token_count = float(loss.item()), int(tokens.item())
        grad_norm = math.sqrt(sum(
            mx.sum(gradient.astype(mx.float32).square()).item()
            for _, gradient in tree_flatten(gradients)
        ))
        if not math.isfinite(loss_value) or not math.isfinite(grad_norm) or grad_norm <= 0:
            raise RuntimeError(f"pilot micro-batch {iteration} has invalid loss or gradient")
        audited = encode_record(tok, row)[1]
        if token_count != audited["completion_tokens"]:
            raise RuntimeError(f"pilot loss mask does not supervise the full assistant suffix for {row['id']}")
        accum = gradients if accum is None else tree_map(lambda old, new: old + new, accum, gradients)
        mx.eval(loss, tokens, accum)
        step = {"micro_batch": iteration, "example_id": row["id"], "loss": loss_value,
                "gradient_l2": grad_norm, "supervised_tokens": token_count,
                "prompt_tokens": audited["prompt_tokens"]}
        if iteration % 4 == 0:
            update_index += 1
            averaged = tree_map(lambda value: value / 4, accum)
            optimizer.update(model, averaged)
            mx.eval(model.trainable_parameters(), optimizer.state)
            adapter_hash = parameter_hash(mx, dict(tree_flatten(model.trainable_parameters())))
            if adapter_hash == last_adapter_hash:
                raise RuntimeError(f"pilot optimizer update {update_index} did not change adapter parameters")
            last_adapter_hash = adapter_hash
            step["optimizer_update"] = update_index
            step["adapter_sha256"] = adapter_hash
            accum = None
        step_rows.append(step)
        print(json.dumps(step, sort_keys=True), flush=True)
    if len(step_rows) != 16 or update_index != 4 or accum is not None:
        raise RuntimeError("pilot did not complete 16 micro-batches and four full updates")
    frozen_after = parameter_hash(mx, _frozen_parameters(model, trainable_names))
    if frozen_before != frozen_after:
        raise RuntimeError("frozen base parameter hash changed during the pilot")
    adapter_after = parameter_hash(mx, dict(tree_flatten(model.trainable_parameters())))
    weights_path = run_dir / "adapters.safetensors"
    mx.save_safetensors(str(weights_path), dict(tree_flatten(model.trainable_parameters())))
    adapter_config = {**ADAPTER_CONFIG, "seed": 42}
    config_path = run_dir / "adapter_config.json"
    config_path.write_bytes(_json_bytes(adapter_config))
    receipt = {
        "schema_version": 1, "status": "passed", "model": MODEL, "revision": REVISION,
        "quantization": QUANTIZATION, "base_conversion_sha256": base_sha,
        "dataset_manifest_sha256": _sha_bytes(manifest_bytes),
        "dataset_train_sha256": splits["train"][1],
        "dataset_mask_audit_sha256": file_hash(audit_path),
        "seed": 42, "max_seq_length": 1024, "pilot_rows": [row["id"] for row in selected],
        "optimizer": "Adam", "learning_rate": 1e-5, "batch_size": 1,
        "gradient_accumulation_steps": 4, "gradient_checkpointing": True,
        "micro_batches": len(step_rows), "optimizer_updates": update_index,
        "adapter": adapter_config,
        "adapted_module_names": [name for name, _ in targets],
        "adapted_module_types": {name: type(module).__name__ for name, module in targets},
        "adapted_module_count": len(targets), "trainable_parameter_count": trainable_count,
        "adapter_parameter_sha256_before": adapter_before,
        "adapter_parameter_sha256_after": adapter_after,
        "adapter_config_sha256": file_hash(config_path),
        "adapter_file_sha256": file_hash(weights_path), "adapter_bytes": weights_path.stat().st_size,
        "frozen_tensor_count": len(_frozen_parameters(model, trainable_names)),
        "frozen_parameters_sha256_before": frozen_before,
        "frozen_parameters_sha256_after": frozen_after,
        "micro_batch_metrics": step_rows,
        **_run_metadata(mx, start, base_sha, memory_before),
    }
    (run_dir / "training.json").write_bytes(_json_bytes(receipt))
    print(json.dumps({"event": "pilot_complete", "updates": update_index,
                      "trainable_parameters": trainable_count,
                      "peak_mlx_memory_bytes": receipt["peak_mlx_memory_bytes"],
                      "duration_seconds": receipt["duration_seconds"]}), flush=True)
    return receipt


class _LossReceipt:
    def __init__(self, path, accumulation):
        self.path = Path(path)
        self.accumulation = accumulation
        self.reports = []
        self.path.write_text("", encoding="utf-8")

    def on_train_loss_report(self, info):
        loss = float(info["train_loss"])
        if not math.isfinite(loss):
            raise RuntimeError(f"non-finite MLX-LM training loss at iteration {info['iteration']}")
        row = {key: value for key, value in info.items()}
        row["optimizer_update"] = info["iteration"] // self.accumulation
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.reports.append(row)
        print(json.dumps({"event": "training_loss", **row}, sort_keys=True), flush=True)


def run_full(*, base, prepared, run_dir, audit_path):
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"full run directory already exists; inspect it before retrying: {run_dir}")
    audit = audit_masking(base=base, prepared=prepared)
    _require_prior_audit(audit_path, audit)
    base_sha = verify_base(Path(base))
    manifest_bytes, manifest, splits = _read_training_rows(Path(prepared))
    train_rows = splits["train"][0]
    if len(train_rows) != 800 or max(row["token_lengths"]["total_tokens"] for row in train_rows) > 1024:
        raise ValueError("full experiment data does not match the frozen 800-example, 1024-token plan")
    tok, _ = load_tokenizer(Path(base))
    run_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
    from mlx_lm.tuner.trainer import TrainingArgs, default_loss, train as mlx_train

    mx.random.seed(42)
    np.random.seed(42)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    memory_before = _system_memory_snapshot()
    model, _ = load(str(base), trust_remote_code=False)
    targets, trainable, trainable_count = _attach_lora(model, mx)
    trainable_names = set(trainable)
    frozen_before = parameter_hash(mx, _frozen_parameters(model, trainable_names))
    adapter_before = parameter_hash(mx, trainable)
    weights_path = run_dir / "adapters.safetensors"
    adapter_config = {
        **ADAPTER_CONFIG,
        "model": str(Path(base).resolve()),
        "fine_tune_type": "lora",
    }
    config_path = run_dir / "adapter_config.json"
    config_path.write_bytes(_json_bytes(adapter_config))
    metrics_path = run_dir / "training_metrics.jsonl"
    callback = _LossReceipt(metrics_path, accumulation=4)
    train_dataset = CacheDataset(ChatDataset(train_rows, tok, mask_prompt=True))
    args = TrainingArgs(
        batch_size=1, iters=2400, val_batches=-1, steps_per_report=4,
        steps_per_eval=0, steps_per_save=200, adapter_file=str(weights_path),
        max_seq_length=1024, grad_checkpoint=True, grad_accumulation_steps=4,
        clear_cache_threshold=2 * 1024**3,
    )
    optimizer = optim.Adam(learning_rate=1e-5)
    mlx_train(model, optimizer, train_dataset, val_dataset=None, args=args,
              loss=default_loss, training_callback=callback)
    if len(callback.reports) != 600 or [row["iteration"] for row in callback.reports] != list(range(4, 2401, 4)):
        raise RuntimeError(f"expected 600 finite optimizer-update loss reports, got {len(callback.reports)}")
    frozen_after = parameter_hash(mx, _frozen_parameters(model, trainable_names))
    if frozen_before != frozen_after:
        raise RuntimeError("frozen base parameter hash changed during full training")
    adapter_after = parameter_hash(mx, dict(tree_flatten(model.trainable_parameters())))
    if adapter_before == adapter_after:
        raise RuntimeError("full training completed without changing adapter parameters")
    receipt = {
        "schema_version": 1, "status": "completed", "model": MODEL, "revision": REVISION,
        "quantization": QUANTIZATION, "base_conversion_sha256": base_sha,
        "dataset_manifest_sha256": _sha_bytes(manifest_bytes),
        "dataset_train_sha256": splits["train"][1],
        "dataset_mask_audit_sha256": file_hash(audit_path),
        "validation_examples_reserved_for_evaluation": len(splits["validation"][0]),
        "final_split_opened": False,
        "configuration": TRAIN_CONFIG,
        "adapter": adapter_config,
        "adapter_config_sha256": file_hash(config_path),
        "adapter_file_sha256": file_hash(weights_path), "adapter_bytes": weights_path.stat().st_size,
        "adapter_parameter_sha256_before": adapter_before,
        "adapter_parameter_sha256_after": adapter_after,
        "adapted_module_names": [name for name, _ in targets],
        "adapted_module_types": {name: type(module).__name__ for name, module in targets},
        "adapted_module_count": len(targets), "trainable_parameter_count": trainable_count,
        "frozen_tensor_count": len(_frozen_parameters(model, trainable_names)),
        "frozen_parameters_sha256_before": frozen_before,
        "frozen_parameters_sha256_after": frozen_after,
        "micro_batch_iterations": 2400, "optimizer_updates": 600,
        "loss_report_count": len(callback.reports),
        "training_metrics_sha256": file_hash(metrics_path),
        "checkpoint_interval_micro_batches": 200,
        "checkpoints": sorted(path.name for path in run_dir.glob("*_adapters.safetensors")),
        **_run_metadata(mx, start, base_sha, memory_before),
    }
    (run_dir / "training.json").write_bytes(_json_bytes(receipt))
    print(json.dumps({"event": "full_training_complete", "updates": 600,
                      "adapter_sha256": receipt["adapter_file_sha256"],
                      "peak_mlx_memory_bytes": receipt["peak_mlx_memory_bytes"],
                      "duration_seconds": receipt["duration_seconds"]}), flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "pilot", "train"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.phase == "audit":
            if args.audit.exists():
                raise FileExistsError(f"audit evidence already exists; inspect it instead of overwriting: {args.audit}")
            args.audit.parent.mkdir(parents=True, exist_ok=True)
            result = audit_masking(base=args.base, prepared=args.prepared)
            args.audit.write_bytes(_json_bytes(result))
            print(json.dumps({"event": "mask_audit_complete", "status": result["status"],
                              "splits": {name: row["exact_token_sequences"]
                                         for name, row in result["splits"].items()}}, sort_keys=True))
        else:
            default_run = ROOT / ("outputs/spider1-text2sql-pilot" if args.phase == "pilot"
                                  else "outputs/spider1-text2sql-full")
            run_dir = args.run_dir or default_run
            if args.phase == "pilot":
                run_pilot(base=args.base, prepared=args.prepared, run_dir=run_dir, audit_path=args.audit)
            else:
                run_full(base=args.base, prepared=args.prepared, run_dir=run_dir, audit_path=args.audit)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"spider training failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
