"""Verify and selectively extract the official Spider 1.0 source archive."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import tomllib
from zipfile import ZipFile

LOG = logging.getLogger(__name__)
_MAX_JSON_BYTES = 40 * 1024**2
_MAX_SQL_BYTES = 2 * 1024**2
_MAX_SQLITE_BYTES = 512 * 1024**2
_MAX_EXTRACTED_BYTES = 1024 * 1024**2
EXPECTED_PARTITIONS = {
    "train": {"file": "train_spider.json", "directory": "database", "examples": 7000, "databases": 140},
    "validation": {"file": "dev.json", "directory": "database", "examples": 1034, "databases": 20},
    "final": {"file": "test.json", "directory": "test_database", "examples": 2147, "databases": 40},
}
EXPECTED_OTHER_TRAIN = {"examples": 1659, "databases": 6}
EXPECTED_TABLE_COUNTS = {"tables.json": 166, "test_tables.json": 206}
_METADATA_FILES = (
    "train_spider.json", "train_others.json", "dev.json", "test.json",
    "tables.json", "test_tables.json", "README.txt",
    "train_gold.sql", "dev_gold.sql", "test_gold.sql",
)


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_zip_json(archive, name, member_info):
    info = member_info.get(f"spider_data/{name}")
    if info is None or info.file_size > _MAX_JSON_BYTES:
        raise ValueError(f"missing or oversized Spider metadata: {name}")
    return json.loads(archive.read(info).decode("utf-8"))


def _selected_members(archive):
    member_info = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                or stat.S_ISLNK(info.external_attr >> 16)):
            raise ValueError(f"unsafe Spider archive member: {info.filename}")
        if info.filename in member_info:
            raise ValueError(f"duplicate Spider archive member: {info.filename}")
        member_info[info.filename] = info

    records = {
        split: _read_zip_json(archive, selection["file"], member_info)
        for split, selection in EXPECTED_PARTITIONS.items()
    }
    other_train = _read_zip_json(archive, "train_others.json", member_info)
    tables = _read_zip_json(archive, "tables.json", member_info)
    test_tables = _read_zip_json(archive, "test_tables.json", member_info)
    for split, selection in EXPECTED_PARTITIONS.items():
        db_ids = {row.get("db_id") for row in records[split] if isinstance(row, dict)}
        if (len(records[split]) != selection["examples"]
                or len(db_ids) != selection["databases"]
                or None in db_ids):
            raise ValueError(f"unexpected official {split} partition size or database coverage")
    db_sets = [
        {row["db_id"] for row in records[split]}
        for split in EXPECTED_PARTITIONS
    ]
    if len(set.union(*db_sets)) != sum(map(len, db_sets)):
        raise ValueError("official train, development, and final database IDs overlap")
    other_ids = {row.get("db_id") for row in other_train if isinstance(row, dict)}
    if (len(other_train) != EXPECTED_OTHER_TRAIN["examples"]
            or len(other_ids) != EXPECTED_OTHER_TRAIN["databases"] or None in other_ids):
        raise ValueError("unexpected official train_others partition")
    if (len(tables) != EXPECTED_TABLE_COUNTS["tables.json"]
            or len(test_tables) != EXPECTED_TABLE_COUNTS["test_tables.json"]):
        raise ValueError("unexpected official Spider schema metadata count")

    selected = {f"spider_data/{name}" for name in _METADATA_FILES}
    for split, selection in EXPECTED_PARTITIONS.items():
        for db_id in {row["db_id"] for row in records[split]}:
            if not isinstance(db_id, str) or not db_id.replace("_", "a").replace("-", "a").isalnum():
                raise ValueError("invalid database identifier in Spider split")
            selected.add(
                f"spider_data/{selection['directory']}/{db_id}/{db_id}.sqlite"
            )
    missing = selected - set(member_info)
    if missing:
        raise ValueError(f"missing required Spider members: {sorted(missing)[:5]}")
    total_size = 0
    for name in selected:
        info = member_info[name]
        if name.endswith(".sqlite"):
            maximum = _MAX_SQLITE_BYTES
        elif name.endswith(".json"):
            maximum = _MAX_JSON_BYTES
        else:
            maximum = _MAX_SQL_BYTES
        if info.file_size > maximum:
            raise ValueError(f"Spider member exceeds its extraction limit: {name}")
        total_size += info.file_size
    if total_size > _MAX_EXTRACTED_BYTES:
        raise ValueError("selected Spider source files exceed the 1 GiB extraction limit")
    return selected, member_info, records, other_train


def extract_spider_archive(archive_path, output, *, expected_sha256, acquisition_revision):
    """Extract only the three isolated Spider partitions and pinned metadata."""
    archive_path, output = Path(archive_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Spider extraction output already exists: {output}")
    actual_sha256 = _file_sha256(archive_path)
    if actual_sha256 != expected_sha256:
        raise ValueError("Spider archive SHA-256 does not match its pinned configuration")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.extract-", dir=output.parent))
    try:
        with ZipFile(archive_path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Spider archive member CRC verification failed")
            selected, member_info, records, other_train = _selected_members(archive)
            extracted_bytes = 0
            member_hashes = {}
            for name in sorted(selected):
                info = member_info[name]
                relative = PurePosixPath(name).relative_to("spider_data")
                destination = staging.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.open(info) as source, destination.open("xb") as target:
                    while chunk := source.read(8 * 1024**2):
                        target.write(chunk)
                        digest.update(chunk)
                        extracted_bytes += len(chunk)
                if destination.stat().st_size != info.file_size:
                    raise ValueError(f"extracted Spider member size mismatch: {name}")
                member_hashes[str(relative)] = digest.hexdigest()

        receipt = {
            "schema_version": 1,
            "archive_sha256": actual_sha256,
            "acquisition_revision": acquisition_revision,
            "extracted_files": len(selected),
            "extracted_bytes": extracted_bytes,
            "source_files_sha256": member_hashes,
            "official_partitions": {
                split: {
                    "source_file": selection["file"],
                    "examples": len(records[split]),
                    "databases": len({row["db_id"] for row in records[split]}),
                }
                for split, selection in EXPECTED_PARTITIONS.items()
            },
            "train_others_examples_excluded": len(other_train),
        }
        (staging / "extraction-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        if output.exists():
            raise FileExistsError(f"Spider extraction output already exists: {output}")
        staging.rename(output)
        return receipt
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        dataset = config["dataset"]
        archive_path = (config_path.parent / dataset["archive"]).resolve()
        output = (config_path.parent / dataset["root"]).resolve()
        receipt = extract_spider_archive(
            archive_path, output,
            expected_sha256=dataset["archive_sha256"],
            acquisition_revision=dataset["archive_acquisition_revision"],
        )
        LOG.info("Extracted %s selected files (%s bytes) to %s",
                 receipt["extracted_files"], receipt["extracted_bytes"], output)
    except (OSError, ValueError, KeyError, TypeError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        LOG.error("Spider source extraction failed: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
