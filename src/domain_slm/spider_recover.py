"""Recover the interrupted Spider run by replaying and verifying its saved trajectory."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .gemma_smoke import MODEL, REVISION, QUANTIZATION, file_hash, parameter_hash, verify_base
from .spider_gemma import load_tokenizer
from .spider_train import (
    ADAPTER_CONFIG, AUDIT, BASE, PREPARED, ROOT, TRAIN_CONFIG, _attach_lora,
    _frozen_parameters, _json_bytes, _read_training_rows, _require_prior_audit,
    _run_metadata, _sha_bytes, _system_memory_snapshot, audit_masking,
)

ORIGINAL = ROOT / "outputs/spider1-text2sql-full"
RECOVERED = ROOT / "outputs/spider1-text2sql-recovered"
INTERVAL = 200
ACCUMULATION = 4
TOTAL = 2400


def _metrics_prefix(path, iterations):
    lines = Path(path).read_bytes().splitlines(keepends=True)
    count = iterations // ACCUMULATION
    if len(lines) < count:
        raise ValueError(f"metrics file has fewer than {count} update reports: {path}")
    prefix = b"".join(lines[:count])
    rows = [json.loads(line) for line in lines[:count]]
    if [r["iteration"] for r in rows] != list(range(ACCUMULATION, iterations + 1, ACCUMULATION)):
        raise ValueError("training metrics are not a contiguous sequence of optimizer updates")
    if any(not math.isfinite(float(row["train_loss"])) for row in rows):
        raise ValueError("training metrics contain non-finite losses")
    return prefix, rows


def _original_identity(source):
    source = Path(source)
    config = json.loads((source / "adapter_config.json").read_text())
    if any(config.get(k) != v for k, v in ADAPTER_CONFIG.items()):
        raise ValueError("interrupted adapter configuration differs from the approved run")
    checkpoints = sorted(source.glob("*_adapters.safetensors"))
    if not checkpoints:
        raise ValueError("the interrupted run has no adapter checkpoints")
    steps = [int(path.name.split("_", 1)[0]) for path in checkpoints]
    if steps != list(range(INTERVAL, steps[-1] + 1, INTERVAL)):
        raise ValueError("interrupted checkpoint intervals are incomplete")
    metrics = source / "training_metrics.jsonl"
    _, rows = _metrics_prefix(metrics, steps[-1])
    # Also validate the unsaved updates after the latest checkpoint for replay comparison.
    line_count = len(metrics.read_bytes().splitlines())
    _, rows = _metrics_prefix(metrics, line_count * ACCUMULATION)
    return {
        "adapter_config_sha256": file_hash(source / "adapter_config.json"),
        "metrics_sha256": file_hash(metrics),
        "reported_updates": len(rows),
        "checkpoints": {str(step): file_hash(path) for step, path in zip(steps, checkpoints)},
    }, rows


class RecoveryCallback:
    def __init__(self, *, mx, model, optimizer, run_dir, source, source_identity,
                 original_rows, offset, rng_initial, bindings):
        self.mx, self.model, self.optimizer = mx, model, optimizer
        self.run_dir, self.source = Path(run_dir), Path(source)
        self.source_identity, self.original_rows = source_identity, original_rows
        self.offset, self.rng_initial, self.bindings = offset, rng_initial, bindings
        self.metrics = self.run_dir / "training_metrics.jsonl"
        self.replay_checks = []
        self.max_loss_difference = 0.0
        self.report_count = offset // ACCUMULATION
        self.token_offset = 0
        if offset:
            _, previous = _metrics_prefix(self.metrics, offset)
            self.token_offset = previous[-1]["trained_tokens"]

    def on_train_loss_report(self, info):
        from mlx.utils import tree_flatten

        iteration = self.offset + int(info["iteration"])
        loss = float(info["train_loss"])
        if not math.isfinite(loss) or iteration % ACCUMULATION:
            raise RuntimeError(f"invalid optimizer update report at microbatch {iteration}")
        row = dict(info, iteration=iteration, optimizer_update=iteration // ACCUMULATION,
                   trained_tokens=int(info["trained_tokens"]) + self.token_offset)
        if iteration // ACCUMULATION <= len(self.original_rows):
            expected = float(self.original_rows[iteration // ACCUMULATION - 1]["train_loss"])
            difference = abs(loss - expected)
            self.max_loss_difference = max(self.max_loss_difference, difference)
            if not math.isclose(loss, expected, rel_tol=1e-5, abs_tol=1e-6):
                raise RuntimeError(
                    f"replay loss diverged at microbatch {iteration}: {loss} versus {expected}"
                )
        with self.metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.report_count += 1

        if iteration % INTERVAL == 0:
            params = dict(tree_flatten(self.model.trainable_parameters()))
            if str(iteration) in self.source_identity["checkpoints"]:
                original = self.source / f"{iteration:07d}_adapters.safetensors"
                expected = self.mx.load(str(original))
                expected_hash = parameter_hash(self.mx, expected)
                actual_hash = parameter_hash(self.mx, params)
                if actual_hash != expected_hash:
                    raise RuntimeError(f"replay adapter tensors differ from original at microbatch {iteration}")
                self.replay_checks.append({"iteration": iteration, "tensor_sha256": actual_hash,
                                           "original_file_sha256": file_hash(original)})
            self._save_checkpoint(iteration, params)
        if iteration % 40 == 0:
            print(json.dumps({"event": "recovery_training_progress", "iteration": iteration,
                              "optimizer_update": iteration // ACCUMULATION, "loss": loss,
                              "peak_mlx_bytes": int(self.mx.get_peak_memory())}), flush=True)

    def _save_checkpoint(self, iteration, params):
        from mlx.utils import tree_flatten

        rng = self.mx.random.state[0]
        if not self.mx.array_equal(rng, self.rng_initial).item():
            raise RuntimeError("MLX random state changed; this runner cannot safely restore it")
        target = self.run_dir / f"checkpoint-{iteration:07d}"
        temporary = self.run_dir / f".checkpoint-{iteration:07d}.tmp"
        if target.exists() or temporary.exists():
            raise FileExistsError(f"checkpoint already exists: {target} or {temporary}")
        temporary.mkdir()
        self.mx.save_safetensors(str(temporary / "adapters.safetensors"), params)
        self.mx.save_safetensors(str(temporary / "optimizer.safetensors"),
                                 dict(tree_flatten(self.optimizer.state)))
        self.mx.save_safetensors(str(temporary / "rng.safetensors"), {"key": rng})
        metadata = {
            "schema_version": 1, "micro_batches": iteration,
            "optimizer_updates": iteration // ACCUMULATION,
            "bindings": self.bindings, "original_run": self.source_identity,
            "metrics_prefix_sha256": file_hash(self.metrics),
            "files_sha256": {name: file_hash(temporary / name) for name in
                             ("adapters.safetensors", "optimizer.safetensors", "rng.safetensors")},
            "rng_policy": "unchanged since deterministic model and LoRA initialization",
            "replay_checks": self.replay_checks,
        }
        (temporary / "state.json").write_bytes(_json_bytes(metadata))
        temporary.rename(target)
        print(json.dumps({"event": "recovery_checkpoint", "iteration": iteration,
                          "path": str(target), "state_sha256": file_hash(target / "state.json")}), flush=True)


def recover(*, base=BASE, prepared=PREPARED, audit_path=AUDIT, source=ORIGINAL,
            run_dir=RECOVERED, resume_state=None):
    base, prepared, run_dir = map(Path, (base, prepared, run_dir))
    source = Path(source) if source is not None else None
    if run_dir.exists():
        raise FileExistsError(f"recovery output already exists; choose a new directory: {run_dir}")
    if source is None:
        source_identity, original_rows = {"mode": "fresh", "checkpoints": {}, "reported_updates": 0}, []
    else:
        source_identity, original_rows = _original_identity(source)
    audit = audit_masking(base=base, prepared=prepared)
    _require_prior_audit(audit_path, audit)
    base_sha = verify_base(base)
    manifest_bytes, _, splits = _read_training_rows(prepared)
    train_rows = splits["train"][0]
    if len(train_rows) != 800 or max(r["token_lengths"]["total_tokens"] for r in train_rows) > 1024:
        raise ValueError("training split differs from the approved 800-example configuration")
    bindings = {
        "model": MODEL, "revision": REVISION, "base_conversion_sha256": base_sha,
        "manifest_sha256": _sha_bytes(manifest_bytes), "train_sha256": splits["train"][1],
        "mask_audit_sha256": file_hash(audit_path), "configuration_sha256": _sha_bytes(_json_bytes(TRAIN_CONFIG)),
    }
    offset, state, prefix = 0, None, b""
    if resume_state:
        resume_state = Path(resume_state)
        state = json.loads((resume_state / "state.json").read_text())
        offset = int(state["micro_batches"])
        if (offset <= 0 or offset >= TOTAL or offset % INTERVAL or state["bindings"] != bindings
                or state["original_run"] != source_identity):
            raise ValueError("resume checkpoint does not match this run and its inputs")
        for name, digest in state["files_sha256"].items():
            if file_hash(resume_state / name) != digest:
                raise ValueError(f"resume checkpoint file changed: {name}")
        prefix, _ = _metrics_prefix(resume_state.parent / "training_metrics.jsonl", offset)
        if _sha_bytes(prefix) != state["metrics_prefix_sha256"]:
            raise ValueError("resume metrics prefix does not match the checkpoint")

    tok, _ = load_tokenizer(base)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "training_metrics.jsonl").write_bytes(prefix)
    (run_dir / "recovery-inputs.json").write_bytes(_json_bytes({
        "bindings": bindings, "original_run": source_identity, "resume_micro_batches": offset,
        "resume_state_sha256": file_hash(resume_state / "state.json") if resume_state else None,
    }))
    start = time.perf_counter()
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm import load
    from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
    from mlx_lm.tuner.trainer import TrainingArgs, default_loss, iterate_batches, train as mlx_train

    mx.random.seed(42)
    np.random.seed(42)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    memory_before = _system_memory_snapshot()
    model, _ = load(str(base), trust_remote_code=False)
    targets, trainable, trainable_count = _attach_lora(model, mx)
    names = set(trainable)
    frozen_before = parameter_hash(mx, _frozen_parameters(model, names))
    adapter_initial = parameter_hash(mx, trainable)
    rng_initial = mx.array(mx.random.state[0])
    mx.eval(rng_initial)
    optimizer = optim.Adam(learning_rate=1e-5)
    if state:
        adapter = mx.load(str(resume_state / "adapters.safetensors"))
        if set(adapter) != names:
            raise ValueError("resume adapter parameter names do not match the approved LoRA targets")
        model.load_weights(list(adapter.items()), strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(resume_state / "optimizer.safetensors")).items()))
        if optimizer.step.item() != offset // ACCUMULATION:
            raise ValueError("resume optimizer step does not match the checkpoint")
        rng = mx.load(str(resume_state / "rng.safetensors"))["key"]
        if not mx.array_equal(rng, rng_initial).item():
            raise ValueError("resume random state cannot be reproduced from deterministic initialization")
    adapter_config = {**ADAPTER_CONFIG, "model": str(base.resolve())}
    config_path = run_dir / "adapter_config.json"
    config_path.write_bytes(_json_bytes(adapter_config))
    callback = RecoveryCallback(mx=mx, model=model, optimizer=optimizer, run_dir=run_dir,
                                source=source or ROOT, source_identity=source_identity, original_rows=original_rows,
                                offset=offset, rng_initial=rng_initial, bindings=bindings)
    if state:
        callback.replay_checks = list(state.get("replay_checks", []))
        _, previous = _metrics_prefix(run_dir / "training_metrics.jsonl", offset)
        callback.max_loss_difference = max(
            (abs(float(row["train_loss"]) - float(original_rows[i]["train_loss"]))
             for i, row in enumerate(previous[:len(original_rows)])), default=0.0,
        )
    dataset = CacheDataset(ChatDataset(train_rows, tok, mask_prompt=True))

    def remaining_batches(**kwargs):
        batches = iterate_batches(**kwargs)
        for _ in range(offset):
            next(batches)
        yield from batches

    args = TrainingArgs(batch_size=1, iters=TOTAL - offset, val_batches=-1, steps_per_report=4,
                        steps_per_eval=0, steps_per_save=TOTAL + 1,
                        adapter_file=str(run_dir / "adapters.safetensors"), max_seq_length=1024,
                        grad_checkpoint=True, grad_accumulation_steps=ACCUMULATION,
                        clear_cache_threshold=2 * 1024**3)
    mlx_train(model, optimizer, dataset, val_dataset=None, args=args, loss=default_loss,
              iterate_batches=remaining_batches if offset else iterate_batches, training_callback=callback)
    _, reports = _metrics_prefix(run_dir / "training_metrics.jsonl", TOTAL)
    if len(reports) != TOTAL // ACCUMULATION or optimizer.step.item() != TOTAL // ACCUMULATION:
        raise RuntimeError("completed run does not contain exactly 600 optimizer updates")
    frozen_after = parameter_hash(mx, _frozen_parameters(model, names))
    if frozen_after != frozen_before:
        raise RuntimeError("frozen base parameters changed during recovery training")
    adapter_after = parameter_hash(mx, dict(tree_flatten(model.trainable_parameters())))
    if adapter_after == adapter_initial:
        raise RuntimeError("recovery training did not change the adapter")
    weights = run_dir / "adapters.safetensors"
    receipt = {
        "schema_version": 1, "status": "completed", "model": MODEL, "revision": REVISION,
        "quantization": QUANTIZATION, "base_conversion_sha256": base_sha,
        "dataset_manifest_sha256": _sha_bytes(manifest_bytes), "dataset_train_sha256": splits["train"][1],
        "dataset_mask_audit_sha256": file_hash(audit_path), "final_split_opened": False,
        "configuration": {**TRAIN_CONFIG, "base_directory": str(base.resolve())}, "adapter": adapter_config,
        "adapter_config_sha256": file_hash(config_path), "adapter_file_sha256": file_hash(weights),
        "adapter_bytes": weights.stat().st_size, "adapter_parameter_sha256_before": adapter_initial,
        "adapter_parameter_sha256_after": adapter_after, "adapted_module_names": [n for n, _ in targets],
        "adapted_module_count": len(targets), "trainable_parameter_count": trainable_count,
        "frozen_tensor_count": len(_frozen_parameters(model, names)),
        "frozen_parameters_sha256_before": frozen_before, "frozen_parameters_sha256_after": frozen_after,
        "micro_batch_iterations": TOTAL, "optimizer_updates": TOTAL // ACCUMULATION,
        "loss_report_count": len(reports), "training_metrics_sha256": file_hash(run_dir / "training_metrics.jsonl"),
        "recovery": {"original_run": source_identity, "resumed_at_micro_batch": offset,
                     "verified_original_checkpoints": callback.replay_checks,
                     "max_replayed_loss_difference": callback.max_loss_difference,
                     "checkpoint_interval_micro_batches": INTERVAL,
                     "optimizer_state_saved": True},
        **_run_metadata(mx, start, base_sha, memory_before),
    }
    (run_dir / "training.json").write_bytes(_json_bytes(receipt))
    print(json.dumps({"event": "recovered_training_complete", "adapter_sha256": receipt["adapter_file_sha256"],
                      "optimizer_updates": receipt["optimizer_updates"],
                      "duration_seconds": receipt["duration_seconds"]}), flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--source", type=Path, default=ORIGINAL)
    parser.add_argument("--fresh", action="store_true", help="start a new run without replaying the interrupted run")
    parser.add_argument("--run-dir", type=Path, default=RECOVERED)
    parser.add_argument("--resume-state", type=Path)
    args = parser.parse_args(argv)
    try:
        recover(base=args.base, prepared=args.prepared, audit_path=args.audit, source=None if args.fresh else args.source,
                run_dir=args.run_dir, resume_state=args.resume_state)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"Spider recovery stopped: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
