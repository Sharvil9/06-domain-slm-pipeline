"""Spider 1.0 source adapter for the shared Text-to-SQL preparation command."""

from collections import Counter, defaultdict, deque
from difflib import SequenceMatcher
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
import platform
import re
import sqlite3
import tempfile
import time
from zipfile import ZipFile

from .spider_gemma import load_tokenizer, measure_record, token_length_summary
from .sql_prepare import (
    SqlExecutionError, _canonical_json, _digest, _normalized_question,
    _read_limited, execute_sqlite, sqlite_schema,
)

LOG = logging.getLogger("domain_slm.spider_prepare")
PARTITIONS = {
    "train": ("train_spider.json", "tables.json", "database"),
    "validation": ("dev.json", "tables.json", "database"),
    "final": ("test.json", "test_tables.json", "test_database"),
}
COMPLEXITIES = ("basic", "intermediate", "advanced", "compound")
ID = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,127}$")
SQL_LEX = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`[^`]*`|\[[^\]]*\]|[\w]+|[^\s]""",
    re.DOTALL,
)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_member(archive, root, name):
    path = root / name
    sha = file_digest(path)
    with archive.open(f"spider_data/{name}") as original:
        if hashlib.file_digest(original, "sha256").hexdigest() != sha:
            raise ValueError(f"extracted file differs from the pinned archive: {name}")
    return path, sha


def sql_profile(sql):
    tokens = [token.casefold() for token in SQL_LEX.findall(sql) if not token.startswith(("--", "/*"))]
    syntax = " ".join(token for token in tokens if token[0] not in "'\"`[")
    operations = {
        "filter": bool(re.search(r"\b(where|having)\b", syntax)),
        "aggregate": bool(re.search(r"\b(count|avg|min|max|sum|group_concat|total) \(", syntax)),
        "join": "join" in tokens,
        "group": "group by" in syntax,
        "order": "order by" in syntax,
        "limit": "limit" in tokens,
        "distinct": "distinct" in tokens,
        "set_operation": bool(re.search(r"\b(union|intersect|except)\b", syntax)),
        "subquery": tokens.count("select") > 1,
    }
    weight = sum(operations.values())
    complexity = ("compound" if operations["subquery"] or operations["set_operation"]
                  else "advanced" if weight >= 3 or tokens.count("join") > 1
                  else "intermediate" if weight >= 1 else "basic")
    shape = " ".join("?" if token.startswith("'") or token.isdecimal() else token
                     for token in tokens if token != ";")
    return complexity, [key for key, present in operations.items() if present], shape


def schema_identity(spec):
    # Identical logical schemas under different database IDs are relevant to deduplication.
    names = spec["table_names_original"]
    columns = spec["column_names_original"]
    signatures = sorted(
        (name.casefold(), sorted((col.casefold(), kind.casefold())
                                 for (idx, col), kind in zip(columns, spec["column_types"], strict=True)
                                 if idx == index))
        for index, name in enumerate(names)
    )
    return _digest(_canonical_json(signatures))


def schema_prompt(path, spec):
    ddl = "\n".join(statement.rstrip().rstrip(";") + ";" for _, statement in sqlite_schema(path))
    names = spec["table_names_original"]
    columns = spec["column_names_original"]

    def column(index):
        table, name = columns[index]
        if not 0 <= table < len(names):
            raise ValueError("invalid key column in Spider schema metadata")
        quote = lambda ident: '"' + ident.replace('"', '""') + '"'
        return f"{quote(names[table])}.{quote(name)}"

    # Include Spider's annotations even when a source SQLite file omits declarations.
    key_lines = []
    for key in spec["primary_keys"]:
        group = key if isinstance(key, list) else [key]
        key_lines.append("PRIMARY KEY (" + ", ".join(map(column, group)) + ")")
    for left, right in spec["foreign_keys"]:
        key_lines.append(f"FOREIGN KEY ({column(left)}) REFERENCES {column(right)}")
    return ddl + ("\n\nSpider key annotations:\n" + "\n".join(key_lines) if key_lines else "")


def databased_order(items, seed):
    """Round robin across databases and complexity strata in a seeded order."""
    def score(*parts):
        return _digest("\0".join(map(str, (seed, *parts))).encode())

    databases = defaultdict(lambda: defaultdict(deque))
    for item in sorted(items, key=lambda item: score(item["id"])):
        databases[item["complexity"]][item["db_id"]].append(item)
    queues = {
        name: deque(databases[name][db] for db in sorted(databases[name], key=lambda db: score(name, db)))
        for name in COMPLEXITIES
    }
    # Alternate complexity while preferring broad database coverage within each level.
    schedule = ("basic", "intermediate", "advanced", "compound",
                "intermediate", "advanced", "basic", "intermediate")
    while any(queues.values()):
        for level in schedule:
            if queues[level]:
                database = queues[level].popleft()
                yield database.popleft()
                if database:
                    queues[level].append(database)


def _build_source(archive, root):
    annotations, records, specs, files, roots = {}, {}, {}, {}, {}
    raw_count = {}
    for split, (examples, metadata, db_dir) in PARTITIONS.items():
        for name in (examples, metadata):
            if name not in annotations:
                path, files[name] = verified_member(archive, root, name)
                annotations[name] = json.loads(_read_limited(path, 40 * 1024**2))
        specs[split] = {row["db_id"]: row for row in annotations[metadata]}
        records[split] = annotations[examples]
        raw_count[split] = {"source_file": examples, "examples": len(records[split]),
                            "databases": len({row["db_id"] for row in records[split]})}
        roots[split] = db_dir
    extra, files["train_others.json"] = verified_member(archive, root, "train_others.json")
    extra_count = len(json.loads(_read_limited(extra, 40 * 1024**2)))
    db_sets = {split: {row["db_id"] for row in rows} for split, rows in records.items()}
    if sum(map(len, db_sets.values())) != len(set.union(*db_sets.values())):
        raise ValueError("official database partitions overlap")
    return records, specs, roots, db_sets, files, raw_count, extra_count


def _pack_rows(records, specs, db_sets, exclude):
    data = {}
    previous_questions = set()
    previous_schema_sql = set()
    previous_schema_questions = defaultdict(set)
    previous_schema_shapes = defaultdict(set)
    for split in ("final", "validation", "train"):
        eligible, local, current = [], set(), []
        signatures = {db: schema_identity(specs[split][db]) for db in db_sets[split]}
        for index, row in enumerate(records[split]):
            db = row["db_id"]
            if not isinstance(db, str) or not ID.fullmatch(db):
                raise ValueError("invalid Spider database ID")
            q, sql = row.get("question"), row.get("query")
            item_id = _digest(f"spider1\0{split}\0{index}\0{db}".encode())
            key = {"id": item_id, "db_id": db, "source_index": index}
            if not isinstance(q, str) or not q.strip() or not isinstance(sql, str) or not sql.strip():
                exclude(split, key, "missing_question_or_gold")
                continue
            normalized = _normalized_question(q)
            normalized_words = " ".join(re.findall(r"\w+", normalized))
            signature = signatures[db]
            level, operations, shape = sql_profile(sql)
            exact_sql = " ".join(token.casefold() if token[:1] not in "'\"`[" else token
                                 for token in SQL_LEX.findall(sql) if token != ";")
            reason = None
            if (db, normalized) in local:
                reason = "duplicate_question_within_database"
            elif normalized in previous_questions or (signature, exact_sql) in previous_schema_sql:
                reason = "exact_cross_partition_duplicate"
            elif shape in previous_schema_shapes[signature] or any(
                SequenceMatcher(None, normalized_words, other, autojunk=False).ratio() >= 0.90
                for other in previous_schema_questions[signature]
            ):
                reason = "near_cross_partition_duplicate"
            local.add((db, normalized))
            current.append((normalized, normalized_words, signature, exact_sql, shape))
            if reason:
                exclude(split, key, reason)
                continue
            eligible.append({**key, "question": q.strip(), "sql": sql.strip(),
                             "complexity": level, "operations": operations})
        for normalized, words, signature, exact_sql, shape in current:
            previous_questions.add(normalized)
            previous_schema_sql.add((signature, exact_sql))
            previous_schema_questions[signature].add(words)
            previous_schema_shapes[signature].add(shape)
        data[split] = eligible
    return data


def prepare_spider(config_path, output, config):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    dataset, selection = config["dataset"], config["selection"]
    path = lambda key: (config_path.parent / dataset[key]).resolve()
    archive_path, root = path("archive"), path("root")
    archive_sha = file_digest(archive_path)
    if archive_sha != dataset["archive_sha256"]:
        raise ValueError("Spider archive SHA-256 mismatch")
    tokenizer, tokenizer_provenance = load_tokenizer(
        (config_path.parent / config["tokenizer"]["converted_base"]).resolve()
    )
    exclusions = []

    def exclude(split, row, reason):
        exclusions.append({"partition": split, "id": row["id"], "db_id": row["db_id"],
                           "source_index": row["source_index"], "reason": reason})

    with ZipFile(archive_path) as archive:
        records, specs, roots, db_sets, source_hashes, raw_count, extra_count = _build_source(archive, root)
        eligible = _pack_rows(records, specs, db_sets, exclude)
        payloads, summaries, database_sha, owners = {}, {}, {}, {}
        validated_rows = 0
        deadline = time.monotonic() + selection["validation_budget_seconds"]
        for split in PARTITIONS:
            prepared, cached_schema, observed = [], {}, []
            for row in databased_order(eligible[split], selection["seed"]):
                if len(prepared) >= selection[split]:
                    exclude(split, row, "selection_budget")
                    continue
                if time.monotonic() >= deadline:
                    raise ValueError("Spider preparation exceeded the total validation budget")
                db = row["db_id"]
                if db not in cached_schema:
                    file, db_sha = verified_member(archive, root, f"{roots[split]}/{db}/{db}.sqlite")
                    own = owners.setdefault(db_sha, split)
                    if own != split:
                        raise ValueError("identical SQLite file bytes cross partitions")
                    cached_schema[db] = (file, schema_prompt(file, specs[split][db]))
                    database_sha[db] = db_sha
                file, schema = cached_schema[db]
                prompt = (
                    "Translate the question into one SQLite SELECT statement. Return SQL only.\n\n"
                    f"Schema:\n{schema}\n\nQuestion: {row['question']}"
                )
                item = {key: row[key] for key in ("id", "db_id", "source_index", "complexity", "operations")}
                item["messages"] = [{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": row["sql"]}]
                try:
                    length = measure_record(tokenizer, item)
                except ValueError:
                    exclude(split, row, "chat_template_boundary")
                    continue
                if length["total_tokens"] > selection["max_tokens"]:
                    exclude(split, row, "sequence_token_limit")
                    continue
                if length["completion_tokens"] > selection["max_completion_tokens"]:
                    exclude(split, row, "completion_token_limit")
                    continue
                try:
                    _, values = execute_sqlite(file, row["sql"])
                except SqlExecutionError as exc:
                    exclude(split, row, f"reference_{exc.category}")
                    continue
                validated_rows += 1
                item["token_lengths"] = length
                item["reference_result_sha256"] = _digest(_canonical_json(values))
                prepared.append(item)
                observed.append(length)
            if len(prepared) != selection[split]:
                raise ValueError(f"{split}: found only {len(prepared)} admissible cases for {selection[split]} requested")
            prepared.sort(key=lambda item: item["id"])
            payloads[split] = b"".join(_canonical_json(item) + b"\n" for item in prepared)
            summaries[split] = {
                "examples": len(prepared), "database_ids": sorted({item["db_id"] for item in prepared}),
                "complexity": dict(Counter(item["complexity"] for item in prepared)),
                "operations": dict(Counter(op for item in prepared for op in item["operations"])),
                "token_lengths": token_length_summary(observed), "assistant_masks_verified": len(observed),
                "reference_queries_validated": len(prepared),
            }
            LOG.info("Prepared %s %s examples from %s databases", len(prepared), split,
                     len(summaries[split]["database_ids"]))

    exclusions.sort(key=lambda row: (row["partition"], row["source_index"]))
    excluded = b"".join(_canonical_json(item) + b"\n" for item in exclusions)
    manifest = {
        "schema_version": 1, "dataset": "spider1", "archive_sha256": archive_sha,
        "runtime": {"python_version": platform.python_version(), "machine": platform.machine(),
                    "platform": platform.platform(), "sqlite_version": sqlite3.sqlite_version},
        "preparation_code_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("spider_prepare.py", "spider_gemma.py", "sql_prepare.py", "spider_source.py")
        },
        "provenance": {key: dataset[key] for key in (
            "source", "archive_source", "archive_acquired_from", "archive_acquisition_revision",
            "release", "license", "license_url", "citation",
        )},
        "source_files_sha256": source_hashes, "database_sha256": database_sha,
        "config_sha256": file_digest(config_path),
        "tokenizer": tokenizer_provenance, "selection": selection, "splits": summaries,
        "official_partitions": raw_count, "out_of_scope_train_others": extra_count,
        "leakage_policy": "disjoint database IDs and bytes; global normalized questions; within matching schemas, exact SQL, literal-insensitive SQL shape, and question similarity >=0.90; final > validation > train",
        "complexity_policy": "local SQL feature strata (not official Spider hardness)",
        "reference_queries_validated": validated_rows,
        "exclusions": {split: dict(Counter(row["reason"] for row in exclusions if row["partition"] == split))
                       for split in PARTITIONS},
        "files_sha256": {f"{split}.jsonl": _digest(data) for split, data in payloads.items()},
        "exclusions_sha256": _digest(excluded),
        "final_sealed": True, "final_evaluation_ready": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        for split, data in payloads.items():
            split_path = staging / f"{split}.jsonl"
            mode = 0o600 if split == "final" else 0o644
            with os.fdopen(os.open(split_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as stream:
                stream.write(data)
        (staging / "exclusions.jsonl").write_bytes(excluded)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest
