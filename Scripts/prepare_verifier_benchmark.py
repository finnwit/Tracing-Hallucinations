"""Compact, unverified verifier input from the generated records.

    python Scripts/prepare_verifier_benchmark.py
    python Scripts/prepare_verifier_benchmark.py --config configs/palma.yaml

With annotations: null every record is kept and its internal states are dropped.
With annotations set to a benchmark JSONL only those records are kept.
"""

from __future__ import annotations

from pathlib import Path

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import iter_jsonl, read_jsonl, record_key, write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths, to_path
from Scripts.common.utils import clean_generated_text


def _sentence_data(answer: str, sentence_texts: list[str]) -> list[dict]:
    """Rebuild the cumulative sentence prefixes required by the verifier."""
    cumulative: list[dict] = []
    cursor = 0
    for sentence in sentence_texts:
        start = answer.find(sentence, cursor)
        if start < 0:
            return [{"cum_sentence": answer}]
        cursor = start + len(sentence)
        cumulative.append({"cum_sentence": answer[:cursor]})

    if not cumulative or cumulative[-1]["cum_sentence"] != answer:
        cumulative.append({"cum_sentence": answer})
    return cumulative


def _compact_response(response: dict, sentence_data: list[dict]) -> dict:
    """Keep the fields the judge prompt reads, and nothing heavy."""
    compact = {
        field: response[field]
        for field in ("generated_text", "prompt", "model_name", "max_new_tokens")
        if field in response
    }
    compact.update(sentence_data=sentence_data, hallucinated=None)
    return compact


def _strip_sentence_data(response: dict, answer: str) -> list[dict]:
    """The response's own cumulative sentences, without the internal states."""
    sentences = response.get("sentence_data") or []
    cumulative = [
        {"cum_sentence": entry["cum_sentence"]}
        for entry in sentences
        if entry.get("cum_sentence")
    ]
    if not cumulative:
        return [{"cum_sentence": answer}]
    return cumulative


def _all_records(source: Path, model_key: str) -> list[dict]:
    """Every record in the source, compacted."""
    ordered: list[dict] = []
    skipped = 0
    for record in iter_jsonl(source):
        response = record.get("responses", {}).get(model_key)
        if response is None or not response.get("generated_text"):
            skipped += 1
            continue
        answer = clean_generated_text(response["generated_text"])
        record["responses"] = {
            model_key: _compact_response(
                response, _strip_sentence_data(response, answer)
            )
        }
        ordered.append(record)
    if skipped:
        print(f"skipped {skipped} records with no {model_key!r} response")
    return ordered


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.generated,
        output_path=layout.verify_input,
    )
    annotations_path = to_path(step.annotations)
    model_key = config_model_key(cfg)

    print(f"run:         {cfg.run_name}")
    print(f"in:          {paths.pipeline_path}")
    print(f"annotations: {annotations_path}")
    print(f"out:         {paths.output_path}")

    layout.snapshot_config()

    if annotations_path is None:
        ordered = _all_records(paths.pipeline_path, model_key)
        write_jsonl(paths.output_path, ordered)
        size_mib = paths.output_path.stat().st_size / (1024 * 1024)
        print(f"Wrote {len(ordered)} compact records to {paths.output_path} ({size_mib:.1f} MiB)")
        return

    annotations = read_jsonl(annotations_path)
    by_key = {record_key(record): record for record in annotations}
    if len(by_key) != len(annotations):
        raise SystemExit("benchmark contains duplicate record keys")

    selected: dict[tuple[int, bool], dict] = {}
    for record in iter_jsonl(paths.pipeline_path):
        key = record_key(record)
        annotation = by_key.get(key)
        if annotation is None:
            continue

        response = record.get("responses", {}).get(model_key)
        if response is None:
            raise SystemExit(f"record {key} has no response {model_key!r}")
        answer = clean_generated_text(response["generated_text"])
        record["responses"] = {
            model_key: _compact_response(
                response, _sentence_data(answer, annotation.get("sentence_texts", []))
            )
        }
        selected[key] = record

    missing = [key for key in by_key if key not in selected]
    if missing:
        raise SystemExit(f"source is missing {len(missing)} benchmark records: {missing[:10]}")

    ordered = [selected[record_key(annotation)] for annotation in annotations]
    write_jsonl(paths.output_path, ordered)
    size_mib = paths.output_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(ordered)} compact records to {paths.output_path} ({size_mib:.1f} MiB)")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
