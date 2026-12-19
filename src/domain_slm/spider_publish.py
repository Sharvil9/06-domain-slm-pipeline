"""Finalize the recorded Spider experiment after validation, with guarded Git publication."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .gemma_smoke import file_hash
from .spider_finish import PROTOCOL_SHA256
from .spider_recover import RECOVERED, ROOT, _metrics_prefix
from .spider_train import _json_bytes


FILES = (
    "PLAN.md", "README.md", "SPEC.md", "src/domain_slm/sql_evaluate.py",
    "src/domain_slm/spider_finish.py", "src/domain_slm/spider_generate.py",
    "src/domain_slm/spider_publish.py", "src/domain_slm/spider_recover.py",
    "src/domain_slm/spider_train.py", "tests/test_sql_evaluate.py",
    "tests/test_spider_recover.py", "evidence/spider1-text2sql/mask-audit.json",
)
EVIDENCE = "evidence/spider1-text2sql/experiment.json"
OUTPUTS = ROOT / "outputs/spider1-text2sql"
FINISH_STATUS = ROOT / "outputs/spider1-text2sql-finish-status.json"
PUBLISH_STATUS = ROOT / "outputs/spider1-text2sql-publication-status.json"
PROTOCOL = ROOT / "configs/spider1-eval-protocol.json"
EXPECTED_REMOTE = "https://github.com/Sharvil9/06-domain-slm-pipeline.git"
START = "<!-- spider-experiment:start -->"
END = "<!-- spider-experiment:end -->"


def _command(args, *, check=True):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(["rtk", "proxy", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, check=check)


def _git(*args):
    return _command(["git", *args]).stdout.strip()


def _status(path, **values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(_json_bytes(values))
    os.replace(temporary, path)


def _changed():
    raw = _command(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"]).stdout
    entries = [item for item in raw.split("\0") if item]
    if any(entry[:2] not in {" M", "??"} for entry in entries):
        raise ValueError("publication requires an unstaged, ordinary working tree")
    return {entry[3:] for entry in entries}


def _remote_head():
    return _git("ls-remote", "origin", "refs/heads/main").split()[0]


def create_guard(path):
    if _git("branch", "--show-current") != "main" or _changed() != set(FILES):
        raise ValueError("working tree does not match the expected experiment files")
    head = _git("rev-parse", "HEAD")
    if _remote_head() != head:
        raise ValueError("remote main differs from the local starting commit")
    remote = _git("remote", "get-url", "origin")
    if remote != EXPECTED_REMOTE:
        raise ValueError("origin is not the approved Project 06 repository")
    guard = {"head": head, "remote": remote,
             "files_sha256": {name: file_hash(ROOT / name) for name in FILES}}
    with Path(path).open("xb") as stream:
        stream.write(_json_bytes(guard))
    return guard


def _verify_guard(guard):
    if (_git("branch", "--show-current") != "main" or _git("rev-parse", "HEAD") != guard["head"]
            or _git("remote", "get-url", "origin") != guard["remote"]
            or _remote_head() != guard["head"] or _changed() != set(FILES)):
        raise ValueError("Git state changed since the publication guard was created")
    if any(file_hash(ROOT / name) != digest for name, digest in guard["files_sha256"].items()):
        raise ValueError("an experiment file changed after the publication guard was created")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resource(receipt):
    return {key: receipt[key] for key in ("duration_seconds", "peak_mlx_memory_bytes", "process_max_rss_bytes")}


def build_evidence():
    training_path = RECOVERED / "training.json"
    training = _read(training_path)
    pilot_path = ROOT / "outputs/spider1-text2sql-pilot-02/training.json"
    pilot = _read(pilot_path)
    base_predictions = OUTPUTS / "base-validation.jsonl"
    adapter_predictions = OUTPUTS / "adapter-validation.jsonl"
    base_generation = _read(base_predictions.with_suffix(".jsonl.receipt.json"))
    adapter_generation = _read(adapter_predictions.with_suffix(".jsonl.receipt.json"))
    base_report_path = OUTPUTS / "base-validation-report.json"
    adapter_report_path = OUTPUTS / "adapter-validation-report.json"
    base_report, adapter_report = _read(base_report_path), _read(adapter_report_path)
    metrics_path = RECOVERED / "training_metrics.jsonl"
    _, metrics = _metrics_prefix(metrics_path, 2400)
    if (training.get("status") != "completed" or training["optimizer_updates"] != 600
            or training.get("final_split_opened") is not False
            or len(metrics_path.read_bytes().splitlines()) != 600
            or training["frozen_parameters_sha256_before"] != training["frozen_parameters_sha256_after"]
            or training["adapter_parameter_sha256_before"] == training["adapter_parameter_sha256_after"]
            or training["adapter_file_sha256"] != file_hash(RECOVERED / "adapters.safetensors")
            or training["adapter_config_sha256"] != file_hash(RECOVERED / "adapter_config.json")
            or training["training_metrics_sha256"] != file_hash(metrics_path)
            or training["dataset_mask_audit_sha256"] != file_hash(ROOT / "evidence/spider1-text2sql/mask-audit.json")
            or file_hash(PROTOCOL) != PROTOCOL_SHA256):
        raise ValueError("training or frozen protocol evidence failed integrity checks")
    if (base_generation["predictions_sha256"] != file_hash(base_predictions)
            or adapter_generation["predictions_sha256"] != file_hash(adapter_predictions)
            or adapter_generation["adapter_sha256"] != training["adapter_file_sha256"]
            or base_generation["base_conversion_sha256"] != training["base_conversion_sha256"]
            or adapter_generation["base_conversion_sha256"] != training["base_conversion_sha256"]
            or base_report["predictions_sha256"] != file_hash(base_predictions)
            or adapter_report["predictions_sha256"] != file_hash(adapter_predictions)
            or base_report["candidate_sha256"] != training["base_conversion_sha256"]
            or adapter_report["candidate_sha256"] != training["adapter_file_sha256"]
            or base_generation["examples"] != 300 or adapter_generation["examples"] != 300
            or base_generation["split_file_sha256"] != adapter_generation["split_file_sha256"]
            or adapter_report["baseline_report_sha256"] != file_hash(base_report_path)
            or any(r["protocol_sha256"] != PROTOCOL_SHA256 or r["examples"] != 300
                   for r in (base_report, adapter_report))):
        raise ValueError("validation reports do not bind the same frozen experiment")
    pilot_metrics = pilot["micro_batch_metrics"]
    if (pilot["optimizer_updates"] != 4 or not all(math.isfinite(x["loss"]) and x["gradient_l2"] > 0
                                                  for x in pilot_metrics)
            or pilot["adapter_file_sha256"] != file_hash(pilot_path.parent / "adapters.safetensors")
            or pilot["frozen_parameters_sha256_before"] != pilot["frozen_parameters_sha256_after"]):
        raise ValueError("pilot evidence failed integrity checks")
    def scores(report):
        return {key: report[key] for key in ("counts", "rates", "strict_failure_counts", "diagnostic_failure_counts")}
    config = dict(training["configuration"])
    config["base_directory"] = "artifacts/gemma4-e4b-4bit"
    losses = [row["train_loss"] for row in metrics]
    return {
        "schema_version": 1, "scope": "first Text-to-SQL experiment; validation only", "final_split_opened": False,
        "model": training["model"], "revision": training["revision"], "configuration": config,
        "base_conversion_sha256": training["base_conversion_sha256"],
        "dataset_manifest_sha256": training["dataset_manifest_sha256"],
        "train_sha256": training["dataset_train_sha256"], "protocol_sha256": PROTOCOL_SHA256,
        "mask_audit_sha256": training["dataset_mask_audit_sha256"],
        "pilot": {"receipt_sha256": file_hash(pilot_path), "micro_batches": pilot["micro_batches"],
                  "optimizer_updates": pilot["optimizer_updates"], "adapted_modules": pilot["adapted_module_count"],
                  "trainable_parameters": pilot["trainable_parameter_count"], "frozen_tensors": pilot["frozen_tensor_count"],
                  "frozen_sha256": pilot["frozen_parameters_sha256_after"],
                  "gradient_l2_min": min(x["gradient_l2"] for x in pilot_metrics),
                  "gradient_l2_max": max(x["gradient_l2"] for x in pilot_metrics),
                  "adapter_sha256": pilot["adapter_file_sha256"], "resources": _resource(pilot)},
        "training": {"receipt_sha256": file_hash(training_path), "micro_batches": 2400, "optimizer_updates": 600,
                     "trainable_parameters": training["trainable_parameter_count"],
                     "adapter_sha256": training["adapter_file_sha256"],
                     "adapter_config_sha256": training["adapter_config_sha256"],
                     "frozen_sha256": training["frozen_parameters_sha256_after"],
                     "metrics_sha256": file_hash(metrics_path), "loss_first": losses[0], "loss_last": losses[-1],
                     "loss_min": min(losses), "loss_max": max(losses), "resources": _resource(training),
                     "recovery": training["recovery"]},
        "validation": {"examples": 300, "databases": base_report["database_count"],
                       "base_predictions_sha256": file_hash(base_predictions),
                       "adapter_predictions_sha256": file_hash(adapter_predictions),
                       "base_report_sha256": file_hash(base_report_path), "adapter_report_sha256": file_hash(adapter_report_path),
                       "base_generation_resources": _resource(base_generation),
                       "adapter_generation_resources": _resource(adapter_generation),
                       "base": scores(base_report), "adapter": scores(adapter_report),
                       "paired": adapter_report["paired_comparison"]},
        "runtime": training["runtime"],
    }


def _section(name, evidence):
    v = evidence["validation"]
    base, adapter = v["base"]["rates"], v["adapter"]["rates"]
    gate = "passed" if v["paired"]["quality_gate"]["passed"] else "failed"
    line = (f"The recovered run completed 600 Adam updates over 2,400 microbatches. "
            f"On the same 300 validation cases, strict SQL correctness was {base['strict_correct']:.1%} "
            f"for the base and {adapter['strict_correct']:.1%} for the adapter; fence diagnostic correctness "
            f"was {base['diagnostic_correct']:.1%} and {adapter['diagnostic_correct']:.1%}. "
            f"The frozen quality gate {gate}. See [the compact receipt](evidence/spider1-text2sql/experiment.json). "
            "The private final split was not opened.")
    return "- [x] " + line if name == "PLAN.md" else line


def publish(guard_path, *, wait, publish_git):
    if wait:
        while True:
            if FINISH_STATUS.is_file():
                stage = _read(FINISH_STATUS).get("stage")
                if stage == "completed":
                    break
                if stage == "failed":
                    raise RuntimeError("validation follow-up failed; inspect its status and log")
            _status(PUBLISH_STATUS, stage="waiting_for_validation")
            time.sleep(30)
    elif _read(FINISH_STATUS).get("stage") != "completed":
        raise ValueError("validation follow-up is not complete")
    guard = _read(guard_path)
    _verify_guard(guard)
    evidence = build_evidence()
    destination = ROOT / EVIDENCE
    if destination.exists():
        raise FileExistsError(f"evidence already exists: {destination}")
    documents = {}
    for name in ("PLAN.md", "README.md", "SPEC.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        if text.count(START) != 1 or text.count(END) != 1:
            raise ValueError(f"missing or ambiguous experiment marker in {name}")
        before, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        documents[name] = before + START + "\n" + _section(name, evidence) + "\n" + END + after
    destination.write_bytes(_json_bytes(evidence))
    for name, text in documents.items():
        (ROOT / name).write_text(text, encoding="utf-8")
    _status(PUBLISH_STATUS, stage="checking")
    checks = _command(["make", "check"], check=False)
    (ROOT / "outputs/spider1-text2sql-final-check.log").write_text(checks.stdout + checks.stderr)
    if checks.returncode:
        raise RuntimeError(f"make check failed with exit code {checks.returncode}")
    _git("diff", "--check")
    if not publish_git:
        _status(PUBLISH_STATUS, stage="prepared", evidence_sha256=file_hash(destination))
        return
    if _git("rev-parse", "HEAD") != guard["head"] or _remote_head() != guard["head"]:
        raise ValueError("Git history changed before publication")
    if _changed() != set(FILES) | {EVIDENCE}:
        raise ValueError("unexpected files appeared before staging")
    for name in set(FILES) - {"PLAN.md", "README.md", "SPEC.md"}:
        if file_hash(ROOT / name) != guard["files_sha256"][name]:
            raise ValueError(f"file changed before staging: {name}")
    _git("add", "--", *FILES, EVIDENCE)
    staged = set(_git("diff", "--cached", "--name-only").splitlines())
    if staged != set(FILES) | {EVIDENCE}:
        raise ValueError("staged files differ from the reviewed experiment allowlist")
    _git("diff", "--cached", "--check")
    _git("commit", "-m", "Complete Gemma Text-to-SQL experiment and recovery evidence")
    commit = _git("rev-parse", "HEAD")
    _status(PUBLISH_STATUS, stage="committed", commit=commit)
    if _remote_head() != guard["head"]:
        raise ValueError("remote main changed after commit; push was not attempted")
    _git("push", "origin", "HEAD:refs/heads/main")
    if _remote_head() != commit:
        raise RuntimeError("push returned but remote main does not match the new commit")
    _status(PUBLISH_STATUS, stage="published", commit=commit, evidence_sha256=file_hash(destination))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--create-guard", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--publish", action="store_true", help="commit and push after checks pass")
    args = parser.parse_args(argv)
    try:
        if args.create_guard:
            create_guard(args.guard)
        else:
            publish(args.guard, wait=args.wait, publish_git=args.publish)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        _status(PUBLISH_STATUS, stage="stopped", error=str(exc))
        print(f"Spider publication stopped: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
