"""JSONL reading and writing shared by the steps.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# (split, user_prompt_index, answerable) is unique per dataset split and is what
# resume, the chunk backfill join, scoring and the human benchmark all key on.
RecordKey = tuple[str, Any, bool]


def record_key(record: dict) -> RecordKey:
    return (
        record.get("split", "train"),
        record.get("user_prompt_index"),
        bool(record.get("answerable", False)),
    )


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Stream records, skipping blank lines. Use when the file may be large."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def read_index(path: Path, promt_index: int, answerable: bool):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line.strip()
            record = json.loads(line)
            if(record.get("user_prompt_index") == promt_index and bool(record.get("answerable")) is answerable):
                return record
    raise ValueError(f"No corresponding record found in {path}")



def write_jsonl(path: Path, records: Iterable[dict], atomic: bool = True) -> None:
    """Write records, replacing the file. Atomic unless told otherwise."""
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(path.suffix + ".tmp") if atomic else path
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if atomic:
        os.replace(target, path)


def append_jsonl(path: Path, record: dict, handle: Any = None) -> None:
    """Append one record. Pass an open handle when appending in a loop."""
    if handle is not None:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def existing_keys(path: Path) -> set[RecordKey]:
    """Keys already in an output file, so a re-run resumes instead of duplicating."""
    if not path.exists():
        return set()
    return {record_key(record) for record in iter_jsonl(path)}


def resolve_model_key(records: list[dict], configured: str | None) -> str:
    """The key inside responses{} to work on.

    None means "the only model in this file", which is the normal case; it is
    read from the first record that has one rather than assumed.
    """
    if configured:
        return configured
    for record in records:
        responses = record.get("responses") or {}
        if responses:
            return next(iter(responses))
    raise SystemExit("No responses{} found in any record; set model_key in the config.")
