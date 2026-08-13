from __future__ import annotations

from pathlib import Path

from Scripts.common.io import read_jsonl, record_key
from Scripts.verifier import taxonomy_ragognizer as taxonomy


def is_verified(response: dict) -> bool:
    return response.get("hallucinated") is not None


def merge_previous(records: list[dict], path: Path, model_key: str) -> list[dict]:
    if not path.exists():
        return records

    previous = read_jsonl(path)
    found = {
        (r.get("verifier_taxonomy"), r.get("verifier_prompt_version"))
        for r in (rec["responses"].get(model_key, {}) for rec in previous)
        if is_verified(r)
    }
    expected = (taxonomy.NAME, taxonomy.VERSION)
    if found - {expected}:
        shown = ", ".join(sorted(f"{t}/{v}" for t, v in found))
        raise SystemExit(
            f"{path} holds {shown}, expected {expected[0]}/{expected[1]}. "
            "Use a new run_name."
        )

    by_key = {record_key(r): r for r in previous}
    print(f"Resuming: merged {len(by_key)} records from {path}")
    return [by_key.get(record_key(r), r) for r in records]
