"""Checks the bounded, pinned Spider archive extractor."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain_slm.spider_source import extract_spider_archive


class SpiderSourceTests(unittest.TestCase):
    def test_selectively_extracts_only_disjoint_official_partition_databases(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            source = work / "spider_data"
            rows = {
                "train_spider.json": [{"db_id": "campus", "question": "Q?", "query": "SELECT 1"}],
                "dev.json": [{"db_id": "sports", "question": "Q?", "query": "SELECT 1"}],
                "test.json": [{"db_id": "albums", "question": "Q?", "query": "SELECT 1"}],
                "train_others.json": [{"db_id": "other", "question": "Q?", "query": "SELECT 1"}],
                "tables.json": [{"db_id": db} for db in ("campus", "sports")],
                "test_tables.json": [{"db_id": db} for db in ("campus", "sports", "albums")],
            }
            for name, value in rows.items():
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value), encoding="utf-8")
            for directory, db in (("database", "campus"), ("database", "sports"),
                                  ("test_database", "albums"), ("database", "unused")):
                path = source / directory / db / f"{db}.sqlite"
                path.parent.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(path) as connection:
                    connection.execute("CREATE TABLE item (id INTEGER PRIMARY KEY)")
                if db == "campus":
                    (path.parent / "schema.sql").write_text("-- not needed", encoding="utf-8")
            for name in ("README.txt", "train_gold.sql", "dev_gold.sql", "test_gold.sql"):
                (source / name).write_text("fixture", encoding="utf-8")
            archive_path = work / "spider.zip"
            with ZipFile(archive_path, "w") as archive:
                for path in source.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(work).as_posix())
            archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            unsafe_archive = work / "unsafe.zip"
            with ZipFile(archive_path) as original, ZipFile(unsafe_archive, "w") as unsafe:
                for info in original.infolist():
                    unsafe.writestr(info.filename, original.read(info))
                unsafe.writestr("../escape.txt", "blocked")
            expected = {
                "train": {"file": "train_spider.json", "directory": "database", "examples": 1, "databases": 1},
                "validation": {"file": "dev.json", "directory": "database", "examples": 1, "databases": 1},
                "final": {"file": "test.json", "directory": "test_database", "examples": 1, "databases": 1},
            }
            output = work / "extracted"
            with patch("domain_slm.spider_source.EXPECTED_PARTITIONS", expected), \
                 patch("domain_slm.spider_source.EXPECTED_OTHER_TRAIN",
                       {"examples": 1, "databases": 1}), \
                 patch("domain_slm.spider_source.EXPECTED_TABLE_COUNTS",
                       {"tables.json": 2, "test_tables.json": 3}):
                receipt = extract_spider_archive(
                    archive_path, output, expected_sha256=archive_sha,
                    acquisition_revision="fixture-revision",
                )
                with self.assertRaises(FileExistsError):
                    extract_spider_archive(
                        archive_path, output, expected_sha256=archive_sha,
                        acquisition_revision="fixture-revision",
                    )
                bad_output = work / "bad-digest"
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    extract_spider_archive(
                        archive_path, bad_output, expected_sha256="0" * 64,
                        acquisition_revision="fixture-revision",
                    )
                unsafe_output = work / "unsafe-extraction"
                with self.assertRaisesRegex(ValueError, "unsafe Spider archive member"):
                    extract_spider_archive(
                        unsafe_archive, unsafe_output,
                        expected_sha256=hashlib.sha256(unsafe_archive.read_bytes()).hexdigest(),
                        acquisition_revision="fixture-revision",
                    )
            self.assertEqual(receipt["extracted_files"], 13)
            self.assertEqual(receipt["official_partitions"]["final"]["databases"], 1)
            self.assertEqual(receipt["train_others_examples_excluded"], 1)
            self.assertTrue((output / "database/campus/campus.sqlite").is_file())
            self.assertTrue((output / "test_database/albums/albums.sqlite").is_file())
            self.assertFalse((output / "database/unused/unused.sqlite").exists())
            self.assertFalse((output / "database/campus/schema.sql").exists())
            self.assertEqual((output.stat().st_mode & 0o777), 0o700)
            self.assertFalse((work / "bad-digest").exists())
            self.assertFalse(unsafe_output.exists())
            self.assertFalse((work / "escape.txt").exists())


if __name__ == "__main__":
    unittest.main()
