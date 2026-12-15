"""Pinned Gemma chat formatting and assistant loss boundaries for Spider."""

import importlib.metadata
import json
from pathlib import Path

from .gemma_smoke import MODEL, QUANTIZATION, REVISION, SOURCE_SHA256, file_hash


TOKENIZER_FILES = (
    "chat_template.jinja", "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json",
)
LENGTH_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def load_tokenizer(base):
    """Load the verified conversion's local tokenizer without reading model weights."""
    base = Path(base).resolve()
    receipt_path = base / "conversion.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt["model"] != MODEL or receipt["revision"] != REVISION
        or receipt["quantization"] != QUANTIZATION
        or any(receipt["source_sha256"].get(name) != sha for name, sha in SOURCE_SHA256.items())
    ):
        raise ValueError("Gemma conversion receipt does not match the verified checkpoint")
    hashes = {name: file_hash(base / name) for name in TOKENIZER_FILES}
    for name, sha in hashes.items():
        if receipt["converted_sha256"].get(name) != sha:
            raise ValueError(f"Gemma tokenizer input changed after conversion: {name}")
    for name in ("chat_template.jinja", "tokenizer.json"):
        if hashes[name] != SOURCE_SHA256[name]:
            raise ValueError(f"Gemma tokenizer input differs from the pinned source: {name}")

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ValueError("Use the existing .venv-gemma4 Python and pinned dependencies") from error
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    return tokenizer, {
        "model": MODEL,
        "revision": REVISION,
        "conversion_receipt_sha256": file_hash(receipt_path),
        "file_sha256": hashes,
        "transformers_version": importlib.metadata.version("transformers"),
        "enable_thinking": False,
        "loss_indexing": "inclusive next-token positions; first token index is 1",
    }


def encode_record(tokenizer, row):
    """Return the full input IDs and audited loss bounds without truncation."""
    messages = row["messages"]
    if [item["role"] for item in messages] != ["user", "assistant"]:
        raise ValueError("Expected exactly one user turn and one SQL completion")
    for item in messages:
        content = item["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Expected a nonempty text message")
        if any(token in content for token in tokenizer.all_special_tokens):
            raise ValueError("Message contains a reserved Gemma control token")

    options = {
        "tokenize": True, "enable_thinking": False, "return_dict": False, "truncation": False,
    }
    prefix = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, **options)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options)
    if not 0 < len(prefix) < len(full) or full[:len(prefix)] != prefix:
        raise ValueError("Gemma prompt is not an exact token prefix of the full example")

    decode_options = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
    expected_prompt = (
        f"{tokenizer.bos_token}<|turn>user\n{messages[0]['content'].strip()}<turn|>\n<|turn>model\n"
    )
    if tokenizer.decode(prefix, **decode_options) != expected_prompt:
        raise ValueError("Gemma prompt does not preserve the full schema and question")
    suffix = tokenizer.decode(full[len(prefix):], **decode_options)
    if suffix != messages[-1]["content"] + "<turn|>\n":
        raise ValueError("Gemma supervised suffix differs from the SQL target and turn ending")

    return full, {
        "prompt_tokens": len(prefix),
        "completion_tokens": len(full) - len(prefix),
        "total_tokens": len(full),
        "loss_start": len(prefix),
        "loss_end": len(full) - 1,
    }


def measure_record(tokenizer, row):
    """Return verified token lengths and the exact supervised target interval."""
    return encode_record(tokenizer, row)[1]


def token_length_summary(counts):
    """Summarize empirical token lengths using nearest-rank percentiles."""
    summary = {}
    for key in LENGTH_KEYS:
        values = sorted(lengths[key] for lengths in counts)
        n = len(values)
        summary[key] = {"count": n, "min": values[0] if n else None,
                        "max": values[-1] if n else None}
        for percent in (50, 90, 95, 99):
            summary[key][f"p{percent}"] = values[(percent * n + 99) // 100 - 1] if n else None
    return summary
