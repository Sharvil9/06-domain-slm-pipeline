"""Evaluate prepared Text-to-SQL predictions on the specified SQLite databases."""

import argparse
from collections import Counter, deque
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sys

from .sql_prepare import SqlExecutionError, _canonical_json, execute_sqlite

LOG = logging.getLogger(__name__)
_DB_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
_PREDICTION_LIMIT = 8192
_TOKEN = re.compile(
    r"(?P<space>\s+)|(?P<comment>--[^\r\n]*|/\*[\s\S]*?\*/)|"
    r"""(?P<quoted>'(?:[^']|'')*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\])|"""
    r"(?P<word>[A-Za-z_][A-Za-z_0-9$]*)|(?P<symbol>[^\s])"
)
_FENCE = re.compile(
    r"\s*```(?:sql|sqlite)?[^\S\r\n]*\r?\n"
    r"(?P<sql>[\s\S]*?)\r?\n```[^\S\r\n]*\s*\Z", re.IGNORECASE
)


def _lex(sql):
    for token in _TOKEN.finditer(sql):
        yield token.lastgroup, token[0]


def _has_outer_order(sql):
    depth = 0
    previous = None
    for kind, value in _lex(sql):
        if kind in {"comment", "space"}:
            continue
        if kind == "symbol" and value == "(":
            depth += 1
        elif kind == "symbol" and value == ")":
            depth -= 1
        current = value.upper() if kind == "word" and depth == 0 else None
        if previous == "ORDER" and current == "BY":
            return True
        previous = current
    return False


def _strict_format(sql):
    if not sql.strip():
        return "empty_output"
    if len(sql) > _PREDICTION_LIMIT or "\x00" in sql:
        return "output_limit"
    tokens = [(kind, value) for kind, value in _lex(sql) if kind != "space"]
    if not tokens or tokens[0][0] != "word" or tokens[0][1].upper() not in {"SELECT", "WITH"}:
        return "invalid_output_format"
    if any(kind == "comment" or (kind == "symbol" and value == "`")
           for kind, value in tokens):
        return "invalid_output_format"
    semicolons = [index for index, token in enumerate(tokens) if token == ("symbol", ";")]
    if semicolons and semicolons != [len(tokens) - 1]:
        return "multiple_statements"
    return None


def _cell_equal(left, right, *, relative, absolute):
    if type(left) in (int, float) and type(right) in (int, float):
        if type(left) is int and type(right) is int:
            return left == right
        return math.isfinite(left) and math.isfinite(right) and math.isclose(
            left, right, rel_tol=relative, abs_tol=absolute,
        )
    return type(left) is type(right) and left == right


def _row_equal(left, right, relative, absolute):
    return len(left) == len(right) and all(
        _cell_equal(a, b, relative=relative, absolute=absolute) for a, b in zip(left, right)
    )


def _rows_bag_equal(expected, actual, relative, absolute):
    if Counter(expected) == Counter(actual):
        return True

    # Approximate equality is not transitive. Find a one-to-one matching rather
    # than sorting, rounding or greedily consuming the first compatible row.
    match_left = {}
    match_right = {}
    for start in range(len(expected)):
        queue = deque([start])
        predecessor = {}
        while queue:
            left = queue.popleft()
            for right, row in enumerate(actual):
                if right in predecessor or not _row_equal(expected[left], row, relative, absolute):
                    continue
                predecessor[right] = left
                if right in match_right:
                    queue.append(match_right[right])
                    continue
                while right is not None:
                    left = predecessor[right]
                    prior = match_left.get(left)
                    match_left[left] = right
                    match_right[right] = left
                    right = prior
                queue.clear()
                break
        if start not in match_left:
            return False
    return True


def _result_failure(reference, predicted, ordered, relative, absolute):
    columns, expected = reference
    returned_columns, actual = predicted
    if columns != returned_columns:
        return "column_mismatch"
    if len(expected) != len(actual):
        return "row_count_mismatch"
    if ordered and all(_row_equal(a, b, relative, absolute) for a, b in zip(expected, actual)):
        return None
    if _rows_bag_equal(expected, actual, relative, absolute):
        return "order_mismatch" if ordered else None
    return "value_mismatch"


def _query_result(database, sql, reference, ordered, relative, absolute):
    try:
        execute_sqlite(database, sql, explain=True)
    except SqlExecutionError as exc:
        return {"parsed": False, "executed": False, "correct": False, "failure": exc.category}
    try:
        predicted = execute_sqlite(database, sql)
    except SqlExecutionError as exc:
        return {"parsed": True, "executed": False, "correct": False, "failure": exc.category}
    failure = _result_failure(reference, predicted, ordered, relative, absolute)
    return {"parsed": True, "executed": True, "correct": failure is None, "failure": failure}


def score_prediction(database, gold, prediction, reference, relative, absolute):
    """Score raw formatting/comparison, with a whole-output Markdown diagnostic."""
    failure = _strict_format(prediction)
    ordered = _has_outer_order(gold)
    if failure is None:
        raw = _query_result(database, prediction, reference, ordered, relative, absolute)
        return {"strict_sql_only": True, "raw": raw, "fence": None}
    diagnostic = None
    fence = _FENCE.fullmatch(prediction) if len(prediction) <= _PREDICTION_LIMIT else None
    if fence and "```" not in fence["sql"]:
        failure = "markdown_fence"
        inner = fence["sql"]
        if _strict_format(inner) is None:
            diagnostic = _query_result(database, inner, reference, ordered, relative, absolute)
    return {
        "strict_sql_only": False,
        "raw": {"parsed": False, "executed": False, "correct": False, "failure": failure},
        "fence": diagnostic,
    }


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_index(payload, value_name):
    index = {}
    for line_number, line in enumerate(payload.decode("utf-8").splitlines(), 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not row["id"] or value_name not in row or row["id"] in index):
            raise ValueError(f"invalid or duplicate id at line {line_number}")
        index[row["id"]] = row
    if not index:
        raise ValueError("empty split or prediction index")
    return index


def _limits(protocol):
    if protocol.get("schema_version") != 1:
        raise ValueError("unsupported SQL evaluation protocol version")
    comparison = protocol["result_comparison"]
    relative, absolute = comparison["relative_float_tolerance"], comparison["absolute_float_tolerance"]
    if not all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e-4
               for value in (relative, absolute)):
        raise ValueError("numeric tolerances must be finite and between 0 and 0.0001")
    criteria = protocol.get("quality_criteria")
    if criteria is not None:
        if not isinstance(criteria, dict):
            raise ValueError("quality criteria must be a JSON object")
        rates = (
            "strict_sql_only_rate_min", "strict_parse_rate_min", "strict_execution_rate_min",
        )
        for key in rates:
            value = criteria.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"quality criterion {key} must be between 0 and 1")
        delta = criteria.get("paired_result_accuracy_delta_min")
        if type(delta) not in (int, float) or not math.isfinite(delta) or not -1 <= delta <= 1:
            raise ValueError("paired result accuracy delta criterion must be between -1 and 1")
        if not isinstance(criteria.get("rationale"), str) or not criteria["rationale"].strip():
            raise ValueError("quality criteria require a rationale")
    return relative, absolute


def evaluate(prepared, database_root, predictions, protocol_path, *, split="validation",
             allow_final=False, candidate=None, candidate_sha256=None, protocol_sha256=None):
    """Evaluate exact prediction coverage against a hash-bound prepared split."""
    prepared, database_root = Path(prepared), Path(database_root).resolve()
    manifest_bytes = (prepared / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    protocol_bytes = Path(protocol_path).read_bytes()
    protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
    manifest, protocol = json.loads(manifest_bytes), json.loads(protocol_bytes)
    relative, absolute = _limits(protocol)
    if protocol["prepared_manifest_sha256"] != manifest_sha:
        raise ValueError("prepared manifest does not match the frozen evaluation protocol")
    if protocol_sha256 is not None and protocol_sha256 != protocol_sha:
        raise ValueError("evaluation protocol SHA-256 mismatch")
    if split not in {"validation", "final"}:
        raise ValueError("evaluation requires validation or final split")
    if split == "final" and not (
        allow_final and candidate and candidate_sha256 and protocol_sha256
    ):
        raise ValueError("final evaluation requires explicit unlock and frozen candidate and protocol hashes")
    if candidate_sha256 is not None and (candidate is None or _file_sha(candidate) != candidate_sha256):
        raise ValueError("frozen candidate SHA-256 mismatch")
    split_path = f"{split}.jsonl"
    split_bytes = (prepared / split_path).read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if manifest["files_sha256"][split_path] != split_sha:
        raise ValueError("prepared split SHA-256 mismatch")
    gold = _load_index(split_bytes, "messages")
    prediction_bytes = Path(predictions).read_bytes()
    proposed = _load_index(prediction_bytes, "prediction")
    if proposed.keys() != gold.keys() or any(not isinstance(row["prediction"], str)
                                            for row in proposed.values()):
        raise ValueError("provide one string prediction for each prepared split id")

    databases = {}
    results, failure_counts, diagnostic_failures, counts = {}, Counter(), Counter(), Counter()
    grouped = {
        "complexity": {},
        "database": {},
    }
    for identifier, row in gold.items():
        db_id = row["db_id"]
        if not isinstance(db_id, str) or not _DB_ID.fullmatch(db_id):
            raise ValueError("invalid prepared database identifier")
        if db_id not in databases:
            database = (database_root / db_id / f"{db_id}.sqlite").resolve()
            if not database.is_relative_to(database_root):
                raise ValueError("prepared database path leaves the database root")
            if manifest["database_sha256"][db_id] != _file_sha(database):
                raise ValueError(f"prepared database SHA-256 mismatch for {db_id}")
            databases[db_id] = database
        database = databases[db_id]
        sql = row["messages"][-1]["content"]
        reference = execute_sqlite(database, sql)
        if hashlib.sha256(_canonical_json(reference[1])).hexdigest() != row["reference_result_sha256"]:
            raise ValueError(f"reference results differ from preparation for id {identifier}")
        score = score_prediction(database, sql, proposed[identifier]["prediction"], reference,
                                 relative, absolute)
        complexity = row.get("complexity", "unspecified")
        if not isinstance(complexity, str) or not complexity:
            raise ValueError(f"missing or invalid local complexity stratum for id {identifier}")
        results[identifier] = {"db_id": db_id, "complexity": complexity, **score}
        raw, fence = score["raw"], score["fence"]
        if raw["failure"]:
            failure_counts[raw["failure"]] += 1
        diagnostic_failure = (fence or raw)["failure"]
        if diagnostic_failure:
            diagnostic_failures[diagnostic_failure] += 1
        counts["strict_sql_only"] += score["strict_sql_only"]
        for metric in ("parsed", "executed", "correct"):
            counts[f"strict_{metric}"] += raw[metric]
            counts[f"diagnostic_{metric}"] += raw[metric] or bool(fence and fence[metric])
        counts["fence_extracted"] += fence is not None
        diagnostic = fence or raw
        metric_values = {
            "strict_sql_only": bool(score["strict_sql_only"]),
            "strict_parsed": bool(raw["parsed"]),
            "strict_executed": bool(raw["executed"]),
            "strict_correct": bool(raw["correct"]),
            "diagnostic_parsed": bool(diagnostic["parsed"]),
            "diagnostic_executed": bool(diagnostic["executed"]),
            "diagnostic_correct": bool(diagnostic["correct"]),
        }
        for dimension, group_name in (("complexity", complexity), ("database", db_id)):
            group = grouped[dimension].setdefault(group_name, {
                "examples": 0, "counts": Counter(), "strict_failure_counts": Counter(),
                "diagnostic_failure_counts": Counter(),
            })
            group["examples"] += 1
            group["counts"].update(metric_values)
            if raw["failure"]:
                group["strict_failure_counts"][raw["failure"]] += 1
            if diagnostic["failure"]:
                group["diagnostic_failure_counts"][diagnostic["failure"]] += 1

    strata = {}
    for dimension, groups in grouped.items():
        strata[dimension] = {}
        for name, group in sorted(groups.items()):
            group_counts = dict(sorted(group["counts"].items()))
            strata[dimension][name] = {
                "examples": group["examples"],
                "counts": group_counts,
                "rates": {key: value / group["examples"] for key, value in group_counts.items()},
                "strict_failure_counts": dict(sorted(group["strict_failure_counts"].items())),
                "diagnostic_failure_counts": dict(sorted(group["diagnostic_failure_counts"].items())),
            }

    return {
        "schema_version": 1, "split": split, "examples": len(gold),
        "database_count": len(databases), "prepared_manifest_sha256": manifest_sha,
        "split_file_sha256": split_sha, "protocol_sha256": protocol_sha,
        "predictions_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "candidate_sha256": candidate_sha256,
        "counts": dict(sorted(counts.items())),
        "rates": {key: value / len(gold) for key, value in sorted(counts.items())},
        "strict_failure_counts": dict(sorted(failure_counts.items())),
        "diagnostic_failure_counts": dict(sorted(diagnostic_failures.items())),
        "strata": strata,
        "per_example": results,
    }


def compare_reports(baseline, candidate, criteria):
    """Compare matched per-example reports and apply the frozen quality gates."""
    identity_fields = (
        "split", "examples", "prepared_manifest_sha256", "split_file_sha256", "protocol_sha256",
    )
    if any(baseline.get(key) != candidate.get(key) for key in identity_fields):
        raise ValueError("baseline and candidate reports do not share the same frozen evaluation inputs")
    if not baseline.get("candidate_sha256") or not candidate.get("candidate_sha256"):
        raise ValueError("paired reports must identify both frozen model artifacts by SHA-256")
    before, after = baseline.get("per_example"), candidate.get("per_example")
    if not isinstance(before, dict) or not isinstance(after, dict) or before.keys() != after.keys():
        raise ValueError("baseline and candidate reports have different per-example coverage")

    paired = Counter()
    strata = {"complexity": {}, "database": {}}

    def diagnostic_correct(row):
        return bool(row["raw"]["correct"] or (row["fence"] and row["fence"]["correct"]))

    def metric_value(row, name):
        if name == "strict_sql_only":
            return row["strict_sql_only"]
        if name == "diagnostic_correct":
            return row["raw"]["correct"] or bool(
                row["fence"] and row["fence"]["correct"]
            )
        return row["raw"][name.removeprefix("strict_")]

    for identifier in before:
        base_row, candidate_row = before[identifier], after[identifier]
        if (base_row.get("db_id", "unspecified"), base_row.get("complexity", "unspecified")) != (
            candidate_row.get("db_id", "unspecified"), candidate_row.get("complexity", "unspecified")
        ):
            raise ValueError("paired reports disagree on prepared database or complexity metadata")
        base_result = base_row["raw"]["correct"]
        candidate_result = candidate_row["raw"]["correct"]
        if candidate_result and not base_result:
            paired["candidate_wins"] += 1
        elif base_result and not candidate_result:
            paired["candidate_losses"] += 1
        else:
            paired["ties"] += 1
        for metric in ("strict_sql_only", "strict_parsed", "strict_executed", "strict_correct",
                       "diagnostic_correct"):
            before_value = metric_value(base_row, metric)
            after_value = metric_value(candidate_row, metric)
            paired[f"{metric}_candidate_wins"] += bool(after_value and not before_value)
            paired[f"{metric}_candidate_losses"] += bool(before_value and not after_value)
        base_diagnostic = diagnostic_correct(base_row)
        candidate_diagnostic = diagnostic_correct(candidate_row)
        if candidate_diagnostic and not base_diagnostic:
            paired["diagnostic_result_candidate_wins"] += 1
        elif base_diagnostic and not candidate_diagnostic:
            paired["diagnostic_result_candidate_losses"] += 1
        else:
            paired["diagnostic_result_ties"] += 1
        for dimension, group_name in ((
            "complexity", base_row.get("complexity", "unspecified")
        ), ("database", base_row.get("db_id", "unspecified"))):
            group = strata[dimension].setdefault(group_name, {
                "examples": 0, "strict_wins": 0, "strict_losses": 0, "strict_ties": 0,
                "diagnostic_wins": 0, "diagnostic_losses": 0, "diagnostic_ties": 0,
            })
            group["examples"] += 1
            if candidate_result and not base_result:
                group["strict_wins"] += 1
            elif base_result and not candidate_result:
                group["strict_losses"] += 1
            else:
                group["strict_ties"] += 1
            if candidate_diagnostic and not base_diagnostic:
                group["diagnostic_wins"] += 1
            elif base_diagnostic and not candidate_diagnostic:
                group["diagnostic_losses"] += 1
            else:
                group["diagnostic_ties"] += 1

    examples = len(before)
    delta = (paired["candidate_wins"] - paired["candidate_losses"]) / examples
    result = {
        "examples": examples,
        "baseline_candidate_sha256": baseline.get("candidate_sha256"),
        "candidate_sha256": candidate.get("candidate_sha256"),
        "result_correctness": {
            "baseline_rate": baseline["rates"]["strict_correct"],
            "candidate_rate": candidate["rates"]["strict_correct"],
            "candidate_wins": paired["candidate_wins"],
            "candidate_losses": paired["candidate_losses"],
            "ties": paired["ties"],
            "paired_delta": delta,
        },
        "diagnostic_correctness": {
            "baseline_rate": baseline["rates"].get("diagnostic_correct", baseline["rates"]["strict_correct"]),
            "candidate_rate": candidate["rates"].get("diagnostic_correct", candidate["rates"]["strict_correct"]),
            "candidate_wins": paired["diagnostic_result_candidate_wins"],
            "candidate_losses": paired["diagnostic_result_candidate_losses"],
            "ties": paired["diagnostic_result_ties"],
            "paired_delta": (paired["diagnostic_result_candidate_wins"]
                             - paired["diagnostic_result_candidate_losses"]) / examples,
        },
        "paired_outcomes": dict(sorted(paired.items())),
        "strata_comparison": {
            dimension: {
                name: {
                    **counts,
                    "strict_paired_delta": (counts["strict_wins"] - counts["strict_losses"]) / counts["examples"],
                    "diagnostic_paired_delta": (counts["diagnostic_wins"] - counts["diagnostic_losses"]) / counts["examples"],
                }
                for name, counts in sorted(groups.items())
            }
            for dimension, groups in strata.items()
        },
    }
    if criteria is not None:
        gates = {
            "strict_sql_only_rate": candidate["rates"]["strict_sql_only"]
            >= criteria["strict_sql_only_rate_min"],
            "strict_parse_rate": candidate["rates"]["strict_parsed"]
            >= criteria["strict_parse_rate_min"],
            "strict_execution_rate": candidate["rates"]["strict_executed"]
            >= criteria["strict_execution_rate_min"],
            "paired_result_accuracy_delta": delta >= criteria["paired_result_accuracy_delta_min"],
        }
        result["quality_gate"] = {
            "passed": all(gates.values()),
            "checks": gates,
            "criteria": {key: value for key, value in criteria.items() if key != "rationale"},
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--database-root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="validation", choices=("validation", "final"))
    parser.add_argument("--allow-final", action="store_true")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--baseline-report", type=Path,
                        help="Matched report from the unmodified base model")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"output already exists: {args.output}")
        report = evaluate(
            args.prepared, args.database_root, args.predictions, args.protocol, split=args.split,
            allow_final=args.allow_final, candidate=args.candidate,
            candidate_sha256=args.candidate_sha256, protocol_sha256=args.protocol_sha256,
        )
        if args.baseline_report:
            baseline_bytes = args.baseline_report.read_bytes()
            baseline = json.loads(baseline_bytes.decode("utf-8"))
            protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
            report["paired_comparison"] = compare_reports(
                baseline, report, protocol.get("quality_criteria"),
            )
            report["baseline_report_sha256"] = hashlib.sha256(baseline_bytes).hexdigest()
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.error("SQL evaluation failed: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
