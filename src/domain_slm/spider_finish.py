"""After a detached recovery run exits successfully, evaluate its adapter on validation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .gemma_smoke import file_hash
from .spider_recover import RECOVERED, ROOT, TOTAL

PROTOCOL_SHA256 = "ea33ce20a2d973bdbe4827acb7fc8f8ed6c199612bbe1784877f43614918e655"


def _status(path, **values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _training_alive(pid):
    result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "command="],
                            capture_output=True, text=True, check=False)
    return result.returncode == 0 and "domain_slm.spider_recover" in result.stdout


def finish(pid, run_dir, status_path):
    run_dir, status_path = Path(run_dir), Path(status_path)
    while _training_alive(pid):
        _status(status_path, stage="waiting_for_training", training_pid=pid)
        time.sleep(30)
    receipt_path = run_dir / "training.json"
    if not receipt_path.is_file():
        raise RuntimeError("training exited without a completion receipt; inspect the recovery log and checkpoint")
    receipt = json.loads(receipt_path.read_text())
    weights = run_dir / "adapters.safetensors"
    if (receipt.get("status") != "completed" or receipt.get("micro_batch_iterations") != TOTAL
            or receipt.get("adapter_file_sha256") != file_hash(weights)):
        raise ValueError("training completion receipt or adapter hash is invalid")

    results = ROOT / "outputs/spider1-text2sql"
    predictions = results / "adapter-validation.jsonl"
    prediction_receipt = predictions.with_suffix(predictions.suffix + ".receipt.json")
    report = results / "adapter-validation-report.json"
    baseline = results / "base-validation-report.json"
    protocol = ROOT / "configs/spider1-eval-protocol.json"
    if file_hash(protocol) != PROTOCOL_SHA256:
        raise ValueError("the frozen evaluation protocol changed")
    baseline_report = json.loads(baseline.read_text())
    if baseline_report.get("protocol_sha256") != PROTOCOL_SHA256 or baseline_report.get("examples") != 300:
        raise ValueError("the baseline report does not match the frozen validation protocol")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")

    if predictions.exists():
        generated = json.loads(prediction_receipt.read_text())
        if (generated.get("adapter_sha256") != receipt["adapter_file_sha256"]
                or generated.get("predictions_sha256") != file_hash(predictions)):
            raise ValueError("existing validation predictions do not match the trained adapter")
    else:
        _status(status_path, stage="generating_validation", training_pid=pid)
        partial = predictions.with_suffix(predictions.suffix + ".partial")
        command = [sys.executable, "-m", "domain_slm.spider_generate", "--mode", "adapter",
                   "--adapter", str(run_dir), "--split", "validation", "--output", str(predictions)]
        if partial.exists():
            command.append("--resume")
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    if not report.exists():
        _status(status_path, stage="evaluating_validation", training_pid=pid)
        subprocess.run([
            sys.executable, "-m", "domain_slm.sql_evaluate", "--prepared", "outputs/spider1-sql-v2",
            "--database-root", "data/raw/spider1/spider_data/database", "--predictions", str(predictions),
            "--protocol", str(protocol), "--protocol-sha256", PROTOCOL_SHA256, "--output", str(report),
            "--candidate", str(weights), "--candidate-sha256", receipt["adapter_file_sha256"],
            "--baseline-report", str(baseline),
        ], cwd=ROOT, env=environment, check=True)
    result = json.loads(report.read_text())
    if (result.get("candidate_sha256") != receipt["adapter_file_sha256"]
            or result.get("predictions_sha256") != file_hash(predictions)
            or result.get("protocol_sha256") != file_hash(protocol) or "paired_comparison" not in result):
        raise ValueError("validation report does not match the completed experiment")
    _status(status_path, stage="completed", training_pid=pid, training_receipt_sha256=file_hash(receipt_path),
            predictions_sha256=file_hash(predictions), report_sha256=file_hash(report),
            quality_gate=result["paired_comparison"]["quality_gate"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-pid", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, default=RECOVERED)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        finish(args.training_pid, args.run_dir, args.status)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        _status(args.status, stage="failed", error=str(exc), training_pid=args.training_pid)
        print(f"Spider validation follow-up stopped: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
