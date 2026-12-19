import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_slm.sql_evaluate import (
    _has_outer_order,
    _limits,
    _result_failure,
    _strict_format,
    compare_reports,
    evaluate,
    main,
    score_prediction,
)
from domain_slm.sql_prepare import _canonical_json, execute_sqlite


class SQLResultTests(unittest.TestCase):
    def test_protocol_quality_criteria_are_validated(self):
        protocol = {
            "schema_version": 1,
            "result_comparison": {"relative_float_tolerance": 1e-7,
                                  "absolute_float_tolerance": 1e-9},
            "quality_criteria": {
                "strict_sql_only_rate_min": 0.9, "strict_parse_rate_min": 0.8,
                "strict_execution_rate_min": 0.8, "paired_result_accuracy_delta_min": 0.05,
                "rationale": "fixed before candidate evaluation",
            },
        }
        self.assertEqual(_limits(protocol), (1e-7, 1e-9))
        protocol["quality_criteria"]["strict_sql_only_rate_min"] = 1.1
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            _limits(protocol)

    def test_paired_comparison_enforces_frozen_quality_gates(self):
        identity = {
            "split": "validation", "examples": 1,
            "prepared_manifest_sha256": "manifest", "split_file_sha256": "split",
            "protocol_sha256": "protocol",
        }
        baseline = {
            **identity, "candidate_sha256": "base", "rates": {
                "strict_sql_only": 1.0, "strict_parsed": 1.0,
                "strict_executed": 1.0, "strict_correct": 0.0,
            },
            "per_example": {"id": {"strict_sql_only": True, "raw": {
                "parsed": True, "executed": True, "correct": False,
            }, "fence": None}},
        }
        candidate = {
            **identity, "candidate_sha256": "adapter", "rates": {
                "strict_sql_only": 1.0, "strict_parsed": 1.0,
                "strict_executed": 1.0, "strict_correct": 1.0,
            },
            "per_example": {"id": {"strict_sql_only": True, "raw": {
                "parsed": True, "executed": True, "correct": True,
            }, "fence": None}},
        }
        criteria = {
            "strict_sql_only_rate_min": 0.9, "strict_parse_rate_min": 0.8,
            "strict_execution_rate_min": 0.8, "paired_result_accuracy_delta_min": 0.05,
            "rationale": "fixture criterion",
        }
        compared = compare_reports(baseline, candidate, criteria)
        self.assertEqual(compared["result_correctness"]["paired_delta"], 1.0)
        self.assertTrue(compared["quality_gate"]["passed"])
        candidate["split_file_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "same frozen evaluation inputs"):
            compare_reports(baseline, candidate, criteria)

    def test_paired_report_separates_strict_and_fence_diagnostic_results(self):
        identity = {
            "split": "validation", "examples": 1,
            "prepared_manifest_sha256": "manifest", "split_file_sha256": "split",
            "protocol_sha256": "protocol",
        }
        baseline = {
            **identity, "candidate_sha256": "base", "rates": {
                "strict_sql_only": 0.0, "strict_parsed": 0.0,
                "strict_executed": 0.0, "strict_correct": 0.0,
                "diagnostic_correct": 1.0,
            },
            "per_example": {"id": {
                "db_id": "school", "complexity": "advanced", "strict_sql_only": False,
                "raw": {"parsed": False, "executed": False, "correct": False,
                        "failure": "markdown_fence"},
                "fence": {"parsed": True, "executed": True, "correct": True, "failure": None},
            }},
        }
        candidate = {
            **identity, "candidate_sha256": "adapter", "rates": {
                "strict_sql_only": 1.0, "strict_parsed": 1.0,
                "strict_executed": 1.0, "strict_correct": 1.0,
                "diagnostic_correct": 1.0,
            },
            "per_example": {"id": {
                "db_id": "school", "complexity": "advanced", "strict_sql_only": True,
                "raw": {"parsed": True, "executed": True, "correct": True, "failure": None},
                "fence": None,
            }},
        }
        compared = compare_reports(baseline, candidate, None)
        self.assertEqual(compared["result_correctness"]["paired_delta"], 1.0)
        self.assertEqual(compared["diagnostic_correctness"]["paired_delta"], 0.0)
        group = compared["strata_comparison"]["complexity"]["advanced"]
        self.assertEqual(group["strict_wins"], 1)
        self.assertEqual(group["diagnostic_ties"], 1)

    def test_unordered_rows_are_a_multiset(self):
        expected = [(1.0, None), (2.0, "b"), (1.0, None)]
        reordered = [expected[1], expected[0], expected[2]]
        self.assertIsNone(_result_failure((2, expected), (2, reordered), False, 1e-7, 1e-9))
        self.assertEqual(
            _result_failure((2, expected), (2, reordered), True, 1e-7, 1e-9), "order_mismatch")
        wrong_duplicates = [expected[1], expected[0], expected[1]]
        self.assertEqual(_result_failure(
            (2, expected), (2, wrong_duplicates), False, 1e-7, 1e-9), "value_mismatch")
        self.assertEqual(_result_failure((2, []), (1, []), False, 1e-7, 1e-9), "column_mismatch")

    def test_numeric_comparison_respects_types_and_allows_nongreedy_matching(self):
        # The first reference can match either value. The second can match only the first.
        first = (1, [(0.0,), (0.1,)])
        second = (1, [(0.05,), (-0.05,)])
        self.assertIsNone(_result_failure(first, second, False, 0.0, 0.075))
        self.assertEqual(_result_failure(
            (1, [(None,)]), (1, [("NULL",)]), False, 1e-7, 1e-9), "value_mismatch")
        self.assertEqual(_result_failure(
            (1, [(123456789,)]), (1, [(123456790,)]), False, 1e-7, 1e-9), "value_mismatch")

    def test_only_outer_reference_order_by_orders_results(self):
        self.assertTrue(_has_outer_order("SELECT a FROM t ORDER /* explanatory */ BY a;"))
        self.assertFalse(_has_outer_order(
            "WITH c AS (SELECT a FROM t ORDER BY a) SELECT 'ORDER BY' FROM c"))
        self.assertFalse(_has_outer_order("SELECT ROW_NUMBER() OVER (ORDER BY a) FROM t"))
        self.assertIsNone(_strict_format("SELECT 'not; a second statement', `column` FROM t;"))
        self.assertEqual(_strict_format("SELECT a; SELECT b;"), "multiple_statements")
        self.assertEqual(_strict_format("SELECT a -- explanation"), "invalid_output_format")


class SQLEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database_root = self.root / "databases"
        self.database = self.database_root / "sample" / "sample.sqlite"
        self.database.parent.mkdir(parents=True)
        connection = sqlite3.connect(self.database)
        with connection:
            connection.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, value REAL)")
            connection.executemany("INSERT INTO sample VALUES (?, ?)", [(1, 3.0), (2, None), (3, 3.0)])
        connection.close()
        self.gold = "SELECT value FROM sample ORDER BY id"
        self.reference = execute_sqlite(self.database, self.gold)

    def score(self, prediction):
        return score_prediction(self.database, self.gold, prediction, self.reference, 1e-7, 1e-9)

    def test_format_parse_execution_and_correctness_are_distinct(self):
        result = self.score(self.gold)
        self.assertTrue(result["strict_sql_only"])
        self.assertTrue(result["raw"]["parsed"])
        self.assertTrue(result["raw"]["executed"])
        self.assertTrue(result["raw"]["correct"])

        syntax_error = self.score("SELECT FROM sample")
        self.assertTrue(syntax_error["strict_sql_only"])
        self.assertFalse(syntax_error["raw"]["parsed"])
        self.assertEqual(syntax_error["raw"]["failure"], "syntax")

        answer = self.score("SELECT value FROM sample WHERE value IS NOT NULL ORDER BY id")
        self.assertTrue(answer["raw"]["executed"])
        self.assertEqual(answer["raw"]["failure"], "row_count_mismatch")
        self.assertEqual(self.score("SELECT value FROM sample ORDER BY value")["raw"]["failure"],
                         "order_mismatch")

    def test_fence_diagnostic_preserves_the_raw_failure(self):
        wrapped = self.score(f"```sqlite\n{self.gold};\n```")
        self.assertFalse(wrapped["strict_sql_only"])
        self.assertEqual(wrapped["raw"]["failure"], "markdown_fence")
        self.assertFalse(wrapped["raw"]["executed"])
        self.assertTrue(wrapped["fence"]["correct"])
        self.assertIsNone(self.score(f"Here is the query:\n```sql\n{self.gold}\n```")["fence"])
        self.assertIsNone(self.score(f"```json\n{self.gold}\n```")["fence"])
        self.assertIsNone(self.score(f"```sql\n{self.gold}\n```\n```sql\n{self.gold}\n```")["fence"])

    def test_integrity_checks_and_final_seal(self):
        prepared = self.root / "prepared"
        prepared.mkdir()
        gold = {
            "id": "one", "db_id": "sample",
            "complexity": "basic",
            "messages": [{"role": "user", "content": "Read values"},
                         {"role": "assistant", "content": self.gold}],
            "reference_result_sha256": hashlib.sha256(_canonical_json(self.reference[1])).hexdigest(),
        }
        split = (json.dumps(gold) + "\n").encode("utf-8")
        (prepared / "validation.jsonl").write_bytes(split)
        (prepared / "final.jsonl").write_bytes(split)
        split_sha = hashlib.sha256(split).hexdigest()
        manifest = json.dumps({
            "files_sha256": {"validation.jsonl": split_sha, "final.jsonl": split_sha},
            "database_sha256": {"sample": hashlib.sha256(self.database.read_bytes()).hexdigest()},
        }).encode("utf-8")
        (prepared / "manifest.json").write_bytes(manifest)
        protocol = self.root / "protocol.json"
        protocol.write_text(json.dumps({
            "schema_version": 1, "prepared_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "result_comparison": {"relative_float_tolerance": 1e-7, "absolute_float_tolerance": 1e-9},
        }), encoding="utf-8")
        predictions = self.root / "predictions.jsonl"
        predictions.write_text(json.dumps({"id": "one", "prediction": self.gold}) + "\n", encoding="utf-8")
        report = evaluate(prepared, self.database_root, predictions, protocol)
        self.assertEqual(report["rates"]["strict_correct"], 1.0)
        self.assertEqual(report["rates"]["diagnostic_correct"], 1.0)
        self.assertEqual(report["strata"]["complexity"]["basic"]["examples"], 1)
        self.assertEqual(report["strata"]["database"]["sample"]["rates"]["strict_correct"], 1.0)
        with self.assertRaisesRegex(ValueError, "explicit unlock"):
            evaluate(prepared, self.database_root, predictions, protocol, split="final")
        with self.assertRaisesRegex(ValueError, "protocol SHA-256 mismatch"):
            evaluate(prepared, self.database_root, predictions, protocol, protocol_sha256="wrong")
        candidate = self.root / "frozen_candidate.json"
        candidate.write_text('{"id":"synthetic-evaluator-fixture"}\n', encoding="utf-8")
        protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "candidate SHA-256 mismatch"):
            evaluate(prepared, self.database_root, predictions, protocol, split="final",
                     allow_final=True, candidate=candidate, candidate_sha256="wrong",
                     protocol_sha256=protocol_hash)
        candidate_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
        final = evaluate(prepared, self.database_root, predictions, protocol, split="final",
                         allow_final=True, candidate=candidate, candidate_sha256=candidate_hash,
                         protocol_sha256=protocol_hash)
        self.assertEqual(final["candidate_sha256"], candidate_hash)
        self.assertEqual(final["rates"]["strict_correct"], 1.0)
        output = self.root / "report.json"
        args = [
            "--prepared", str(prepared), "--database-root", str(self.database_root),
            "--predictions", str(predictions), "--protocol", str(protocol), "--output", str(output),
        ]
        self.assertEqual(main(args), 0)
        with self.assertLogs(level="ERROR"):
            self.assertEqual(main(args), 2)
        predictions.write_text('{"id":"other","prediction":"SELECT 1"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "one string prediction"):
            evaluate(prepared, self.database_root, predictions, protocol)
        (prepared / "validation.jsonl").write_bytes(split + b"\n")
        with self.assertRaisesRegex(ValueError, "split SHA-256 mismatch"):
            evaluate(prepared, self.database_root, predictions, protocol)


if __name__ == "__main__":
    unittest.main()
