"""Integration of the Spider adapter with the shared bounded SQLite runner."""

import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from domain_slm.spider_prepare import file_digest, prepare_spider
from domain_slm.sql_prepare import SqlExecutionError, execute_sqlite


class SpiderPreparationTests(unittest.TestCase):
    def test_pinned_files_keys_disjoint_splits_and_private_final(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "spider_data"
            root.mkdir()
            dev_tables, test_tables = [], []
            fixtures = (
                ("train_spider.json", "database", "campus", "Which doors are open?", dev_tables),
                ("dev.json", "database", "sports", "What is the team count?", dev_tables),
                ("test.json", "test_database", "albums", "Which albums were filed?", test_tables),
            )
            for source, directory, db, question, metadata in fixtures:
                path = root / directory / db / f"{db}.sqlite"
                path.parent.mkdir(parents=True)
                with sqlite3.connect(path) as conn:
                    conn.executescript(
                        "CREATE TABLE parent(id INTEGER PRIMARY KEY);"
                        "CREATE TABLE child(parent_id INTEGER REFERENCES parent(id));"
                        "INSERT INTO parent VALUES (1); INSERT INTO child VALUES (1);"
                    )
                    conn.execute("INSERT INTO parent VALUES (?)", (len(question),))
                rows = [{"db_id": db, "question": question, "query": "SELECT id FROM parent"}]
                # Distinct answers with a repeated question must stay out of a lower-priority partition.
                if db == "campus":
                    rows.append({"db_id": db, "question": fixtures[-1][3], "query": "SELECT 1"})
                (root / source).write_text(json.dumps(rows))
                metadata.append({
                    "db_id": db, "table_names_original": ["parent", "child"],
                    "column_names_original": [[-1, "*"], [0, "id"], [1, "parent_id"]],
                    "column_types": ["text", "number", "number"],
                    "primary_keys": [1], "foreign_keys": [[2, 1]],
                })
            for filename, data in (("tables.json", dev_tables), ("test_tables.json", test_tables),
                                   ("train_others.json", [])):
                (root / filename).write_text(json.dumps(data))
            archive = root.parent / "spider.zip"
            with ZipFile(archive, "w") as out:
                for file in root.rglob("*"):
                    if file.is_file():
                        out.write(file, file.relative_to(root.parent))
            cfg = root.parent / "config.toml"
            cfg.write_text("# fixture")
            settings = {
                "dataset": {
                    "archive": archive.name, "root": root.name, "archive_sha256": file_digest(archive),
                    "archive_acquired_from": "local fixture",
                    "archive_acquisition_revision": "fixture",
                    **dict.fromkeys(("source", "archive_source", "release", "license", "license_url",
                                    "citation"), "local fixture"),
                },
                "selection": {"train": 1, "validation": 1, "final": 1, "seed": 42, "max_tokens": 128,
                              "max_completion_tokens": 32, "validation_budget_seconds": 10},
                "tokenizer": {"converted_base": "."},
            }
            measured = {"prompt_tokens": 60, "completion_tokens": 8, "total_tokens": 68,
                        "loss_start": 60, "loss_end": 67}
            output = root.parent / "output"
            with patch("domain_slm.spider_prepare.load_tokenizer", return_value=(object(), {})), \
                 patch("domain_slm.spider_prepare.measure_record", return_value=measured):
                # Test split integrity without making the fixture DBs logical-schema clones.
                with patch("domain_slm.spider_prepare.schema_identity", side_effect=lambda spec: spec["db_id"]):
                    manifest = prepare_spider(cfg, output, settings)
                with self.assertRaises(FileExistsError):
                    prepare_spider(cfg, output, settings)
            self.assertEqual(manifest["reference_queries_validated"], 3)
            self.assertEqual(manifest["exclusions"]["train"], {"exact_cross_partition_duplicate": 1})
            self.assertEqual({item["database_ids"][0] for item in manifest["splits"].values()},
                             {"campus", "sports", "albums"})
            self.assertEqual(os.stat(output / "final.jsonl").st_mode & 0o777, 0o600)
            train = json.loads((output / "train.jsonl").read_text())
            self.assertIn("FOREIGN KEY (\"child\".\"parent_id\") REFERENCES \"parent\".\"id\"",
                          train["messages"][0]["content"])
            self.assertEqual(file_digest(output / "train.jsonl"), manifest["files_sha256"]["train.jsonl"])
            db_path = root / "database/campus/campus.sqlite"
            self.assertEqual(execute_sqlite(db_path, "SELECT id FROM parent ORDER BY id")[1],
                             [(1,), (len(fixtures[0][3]),)])
            self.assertEqual(execute_sqlite(db_path, "SELECT date('2024-01-01')")[1],
                             [("2024-01-01",)])
            for clock_query in ("SELECT datetime()", "SELECT strftime('%Y')", "SELECT date('now')"):
                with self.subTest(query=clock_query), self.assertRaises(SqlExecutionError):
                    execute_sqlite(db_path, clock_query)
            with self.assertRaises(SqlExecutionError):
                execute_sqlite(db_path, "DELETE FROM parent")
            self.assertEqual(file_digest(db_path), manifest["database_sha256"]["campus"])

            failed_output = root.parent / "failed-output"
            with patch("pathlib.Path.write_text", side_effect=OSError("disk full")):
                with patch("domain_slm.spider_prepare.load_tokenizer", return_value=(object(), {})), \
                     patch("domain_slm.spider_prepare.measure_record", return_value=measured), \
                     patch("domain_slm.spider_prepare.schema_identity",
                           side_effect=lambda spec: spec["db_id"]):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        prepare_spider(cfg, failed_output, settings)
            self.assertFalse(failed_output.exists())
            self.assertEqual(list(root.parent.glob(".failed-output.staging-*")), [])
