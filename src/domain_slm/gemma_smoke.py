"""Single-host Gemma 4 Text-to-SQL adapter smoke test on Apple Silicon."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

MODEL = "google/gemma-4-E4B-it"
REVISION = "ee0ef6023621cff504d758262d4e04895a5af4a2"
SOURCE_SHA256 = {
    "model.safetensors": "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "config.json": "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
}
QUANTIZATION = {"bits": 4, "group_size": 64, "mode": "affine"}
ADAPTER = {
    "fine_tune_type": "lora",
    "num_layers": 2,
    "lora_parameters": {"rank": 4, "scale": 8.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]},
}
LEARNING_RATE = 1e-4
SEED = 42
MAX_LENGTH = 256
MAX_GENERATION = 64


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_files(path):
    return {
        file.name: file_hash(file)
        for file in sorted(path.iterdir())
        if file.is_file() and file.suffix in {".json", ".safetensors", ".jinja", ".model"}
        and file.name != "conversion.json"
    }


def write_receipt(path, receipt):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def runtime(mx, started):
    device = mx.device_info()
    return {
        "duration_seconds": round(time.monotonic() - started, 3),
        "pid": os.getpid(),
        "mlx_peak_bytes": mx.get_peak_memory(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "macos": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "device": device["device_name"],
        "unified_memory_bytes": device["memory_size"],
        "metal_recommended_working_set_bytes": device["max_recommended_working_set_size"],
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("mlx", "mlx-metal", "mlx-lm", "transformers", "huggingface-hub")
        },
    }


def convert(mx, snapshot, base, started):
    from mlx_lm.convert import convert as mlx_convert

    if snapshot.name != REVISION:
        raise ValueError(f"Expected a local Hugging Face snapshot directory named {REVISION}")
    source = model_files(snapshot)
    if any(source.get(name) != sha for name, sha in SOURCE_SHA256.items()):
        raise ValueError("Official checkpoint, configuration, or tokenizer SHA-256 mismatch")
    config = json.loads((snapshot / "config.json").read_text())
    if config["model_type"] != "gemma4" or config["text_config"]["hidden_size"] != 2560:
        raise ValueError("Unexpected Gemma 4 E4B configuration")
    mlx_convert(
        str(snapshot), str(base), quantize=True, dtype="bfloat16",
        q_bits=QUANTIZATION["bits"], q_group_size=QUANTIZATION["group_size"],
        q_mode=QUANTIZATION["mode"],
    )
    write_receipt(base / "conversion.json", {
        "model": MODEL, "revision": REVISION, "source_sha256": source,
        "source_architecture": config["architectures"],
        "converted_sha256": model_files(base), "quantization": QUANTIZATION,
        "conversion_dtype": "bfloat16", "runtime": runtime(mx, started),
    })


def verify_base(base):
    receipt_path = base / "conversion.json"
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt["model"] != MODEL or receipt["revision"] != REVISION
        or any(receipt["source_sha256"].get(name) != sha for name, sha in SOURCE_SHA256.items())
        or receipt["quantization"] != QUANTIZATION
        or model_files(base) != receipt["converted_sha256"]
    ):
        raise ValueError("The converted base does not match its pinned conversion receipt")
    return file_hash(receipt_path)


def format_record(tokenizer, row):
    messages = row["messages"]
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected one user message followed by one SQL target")
    options = {"tokenize": True, "enable_thinking": False, "return_dict": False}
    prefix = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, **options)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options)
    if full[:len(prefix)] != prefix or not len(prefix) < len(full) <= MAX_LENGTH:
        raise ValueError("Chat template did not yield a bounded, exact token prefix")
    suffix = tokenizer.decode(full[len(prefix):], skip_special_tokens=False)
    if suffix.rstrip() != messages[-1]["content"] + "<turn|>":
        raise ValueError(f"Unexpected supervised chat suffix: {suffix!r}")
    return prefix, full, suffix


def parameter_hash(mx, parameters):
    # Hash each tensor in place with its original dtype, including packed integer weights.
    digest = hashlib.sha256()
    for name, array in sorted(parameters.items()):
        digest.update(json.dumps([name, array.shape, str(array.dtype)]).encode())
        digest.update(memoryview(array.flatten().view(mx.uint8)))
    return digest.hexdigest()


def train(mx, base, dataset, run, started):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.trainer import default_loss
    from mlx_lm.tuner.utils import linear_to_lora_layers

    base_hash = verify_base(base)
    manifest = json.loads((dataset.parent / "manifest.json").read_text())
    dataset_hash = file_hash(dataset)
    if (
        dataset.name != "train.jsonl" or manifest["final_evaluation_ready"] is not False
        or manifest["files_sha256"]["train.jsonl"] != dataset_hash
        or manifest["source"] != "Synthetic Text-to-SQL examples authored for this repository"
    ):
        raise ValueError("Run this mechanics test only with the prepared synthetic SQL training split")
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    if len(rows) < 2 or len({row["id"] for row in rows[:2]}) != 2:
        raise ValueError("The smoke test needs two distinct examples")
    run.mkdir(parents=True)
    mx.random.seed(SEED)
    model, tokenizer = load(str(base))
    model.freeze()
    modules = dict(model.named_modules())
    targets = [
        name for name, layer in modules.items()
        if name.endswith(".self_attn.q_proj")
        and any(layer is block.self_attn.q_proj for block in model.layers[-2:])
    ]
    if len(targets) != ADAPTER["num_layers"] or not all(
        isinstance(modules[n], nn.QuantizedLinear) for n in targets
    ):
        raise ValueError("Expected two quantized query projections in the final two layers")
    linear_to_lora_layers(model, ADAPTER["num_layers"], ADAPTER["lora_parameters"])
    model.train()
    def adapter_params():
        return dict(tree_flatten(model.trainable_parameters()))

    expected = {f"{name}.{leaf}" for name in targets for leaf in ("lora_a", "lora_b")}
    initial = adapter_params()
    if set(initial) != expected:
        raise ValueError("Unexpected trainable parameter set")
    def frozen():
        return {k: v for k, v in tree_flatten(model.parameters()) if k not in expected}

    frozen_before = parameter_hash(mx, frozen())
    adapter_before = parameter_hash(mx, initial)
    step_fn = nn.value_and_grad(model, default_loss)
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    steps = []
    for index, row in enumerate(rows[:2], 1):
        prefix, full, suffix = format_record(tokenizer, row)
        # default_loss indexes next-token targets from 1, inclusive at both ends.
        (loss, tokens), gradients = step_fn(
            model, mx.array([full]), mx.array([[len(prefix), len(full) - 1]])
        )
        grad_norm = math.sqrt(sum(
            mx.sum(grad.astype(mx.float32).square()).item() for _, grad in tree_flatten(gradients)
        ))
        loss_value, token_count = loss.item(), tokens.item()
        if not math.isfinite(loss_value) or not (math.isfinite(grad_norm) and grad_norm > 0):
            raise RuntimeError(f"Invalid optimizer inputs at step {index}")
        if token_count != len(full) - len(prefix):
            raise RuntimeError("The loss mask does not match the verified assistant span")
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        step_hash = parameter_hash(mx, adapter_params())
        if step_hash == (steps[-1]["adapter_sha256"] if steps else adapter_before):
            raise RuntimeError(f"Step {index} did not change adapter weights")
        steps.append({
            "step": index, "example_id": row["id"], "loss": loss_value,
            "gradient_l2": grad_norm, "masked_prompt_tokens": len(prefix),
            "supervised_tokens": token_count, "supervised_text": suffix,
            "adapter_sha256": step_hash,
        })
        print(json.dumps(steps[-1]), flush=True)
    frozen_after = parameter_hash(mx, frozen())
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen base tensors changed during training")
    weights = run / "adapters.safetensors"
    mx.save_safetensors(str(weights), adapter_params())
    write_receipt(run / "adapter_config.json", ADAPTER)
    write_receipt(run / "training.json", {
        "runtime": runtime(mx, started), "base_conversion_sha256": base_hash,
        "train_jsonl_sha256": dataset_hash,
        "dataset_manifest_sha256": file_hash(dataset.parent / "manifest.json"),
        "seed": SEED, "max_length": MAX_LENGTH,
        "optimizer": "Adam", "learning_rate": LEARNING_RATE, "batch_size": 1,
        "adapter_config": ADAPTER, "adapter_config_sha256": file_hash(run / "adapter_config.json"),
        "adapter_tensors_before_sha256": adapter_before,
        "adapter_tensors_after_sha256": steps[-1]["adapter_sha256"],
        "adapter_file_sha256": file_hash(weights), "adapter_bytes": weights.stat().st_size,
        "trainable_parameters": sum(value.size for value in initial.values()),
        "base_target_types": {name: type(modules[name]).__name__ for name in targets},
        "trainable_names": sorted(expected), "frozen_tensors": len(frozen()),
        "frozen_before_sha256": frozen_before, "frozen_after_sha256": frozen_after,
        "steps": steps,
    })


def infer(mx, base, dataset, run, started):
    from mlx.utils import tree_flatten
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    training = json.loads((run / "training.json").read_text())
    if (
        training["base_conversion_sha256"] != verify_base(base)
        or training["adapter_file_sha256"] != file_hash(run / "adapters.safetensors")
        or training["adapter_config_sha256"] != file_hash(run / "adapter_config.json")
        or training["train_jsonl_sha256"] != file_hash(dataset)
    ):
        raise ValueError("Base, data, or adapter integrity check failed before reload")
    model, tokenizer = load(str(base), adapter_path=str(run))
    params = dict(tree_flatten(model.parameters()))
    adapters = {name: params[name] for name in training["trainable_names"]}
    adapter_hash = parameter_hash(mx, adapters)
    if adapter_hash != training["adapter_tensors_after_sha256"]:
        raise RuntimeError("Reloaded adapter tensors do not match the final trained tensors")
    row = json.loads(dataset.read_text().splitlines()[0])
    prefix, _, _ = format_record(tokenizer, row)
    pieces = []
    last = None
    for last in stream_generate(
        model, tokenizer, prefix, max_tokens=MAX_GENERATION, sampler=make_sampler(temp=0.0)
    ):
        pieces.append(last.text)
    prediction = "".join(pieces)
    if last is None or not prediction.strip():
        raise RuntimeError("The reloaded model produced no text")
    write_receipt(run / "inference.json", {
        "runtime": runtime(mx, started), "training_receipt_sha256": file_hash(run / "training.json"),
        "reloaded_adapter_tensors_sha256": adapter_hash, "example_id": row["id"],
        "prompt": row["messages"][0]["content"], "prediction": prediction,
        "decoding": "greedy", "max_tokens": MAX_GENERATION,
        "generated_tokens": last.generation_tokens, "finish_reason": last.finish_reason,
    })
    print(prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    conversion = commands.add_parser("convert")
    conversion.add_argument("snapshot", type=Path)
    conversion.add_argument("base", type=Path)
    for name in ("train", "infer"):
        command = commands.add_parser(name)
        command.add_argument("base", type=Path)
        command.add_argument("dataset", type=Path, help="Prepared synthetic SQL train.jsonl")
        command.add_argument("run", type=Path)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("This smoke test requires native Apple Silicon")
    import mlx.core as mx

    if not mx.metal.is_available():
        parser.error("MLX cannot access Apple Metal")
    mx.set_cache_limit(512 * 1024**2)
    started = time.monotonic()
    if args.command == "convert":
        convert(mx, args.snapshot, args.base, started)
    else:
        operation = train if args.command == "train" else infer
        operation(mx, args.base, args.dataset, args.run, started)


if __name__ == "__main__":
    main()
