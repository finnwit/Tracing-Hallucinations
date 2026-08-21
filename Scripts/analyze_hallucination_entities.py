"""Check whether each first hallucinated model token is inside a spaCy entity.

Input must be the step-3 output from ``Scripts/annotate_tokens.py``. spaCy sees
each *full* generated answer, preserving the context required for NER; the
script then checks whether an entity span overlaps the first token labelled
hallucinated by the generation model's tokenizer.

Examples:
    uv run python Scripts/analyze_hallucination_entities.py \
        --input output/my-run/03_annotate_tokens/token-annotations.jsonl
    uv run python Scripts/analyze_hallucination_entities.py \
        --input token-annotations.jsonl --output target-type-percentages.json

The spaCy pipeline must be installed once, for example:
    uv run python -m spacy download en_core_web_sm
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    # Works when run as ``python -m Scripts.analyze_hallucination_entities``.
    from Scripts.common.io import iter_jsonl
except ModuleNotFoundError:
    # Also support the direct command shown in this module's usage examples.
    from common.io import iter_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Step-3 token-annotations JSONL."
    )
    parser.add_argument(
        "--model-key",
        default=None,
        help="Key under responses{}. Defaults to the first response key encountered.",
    )
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report.")
    return parser.parse_args()


def first_hallucinated_token(response: dict[str, Any]) -> tuple[str, int, int] | None:
    """Return the annotated text and character interval of its first bad token."""
    annotation = response.get("annotate_tokens")
    if not annotation:
        return None

    labels = annotation.get("token_labels") or []
    offsets = annotation.get("token_offsets") or []
    if len(labels) != len(offsets):
        raise ValueError("token_labels and token_offsets have different lengths")

    first_index = next((index for index, label in enumerate(labels) if label), None)
    if first_index is None:
        return None
    start, end = offsets[first_index]
    text = annotation.get("generated_text", "")
    if not (0 <= start < end <= len(text)):
        raise ValueError(f"invalid token offset [{start}, {end}) for text of length {len(text)}")
    return text, start, end


def percentage(numerator: int, denominator: int) -> float | None:
    return round(100 * numerator / denominator, 2) if denominator else None


def target_type(overlapping_entities: list, overlapping_tokens: list) -> str:
    """Assign one mutually exclusive category to a first hallucinated token."""
    if overlapping_entities:
        return f"ENTITY_{overlapping_entities[0].label_}"
    if not overlapping_tokens:
        return "NO_SPACY_TOKEN"
    # A model token can straddle a spaCy token boundary. Prefer the token with
    # the greatest overlap; ties keep spaCy's left-to-right order.
    return f"POS_{overlapping_tokens[0].pos_}"


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input file does not exist: {args.input}")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    try:
        import spacy
    except ImportError as error:
        raise SystemExit("spaCy is not installed. Run `uv sync` first.") from error

    try:
        nlp = spacy.load(args.spacy_model)
    except OSError as error:
        raise SystemExit(
            f"spaCy model {args.spacy_model!r} is unavailable. Install it with:\n"
            f"  uv run python -m spacy download {args.spacy_model}"
        ) from error

    model_key = args.model_key
    targets: list[dict] = []
    for record in iter_jsonl(args.input):
        responses = record.get("responses") or {}
        if model_key is None and responses:
            model_key = next(iter(responses))
        if model_key not in responses:
            continue
        response = responses[model_key]
        if response.get("hallucinated") is None:
            continue
        if not response.get("hallucinated"):
            continue
        target = first_hallucinated_token(response)
        if target is None:
            continue
        text, start, end = target
        targets.append(
            {
                "text": text,
                "token_start": start,
                "token_end": end,
            }
        )

    if model_key is None:
        raise SystemExit("No responses{} found in the input.")

    target_types: Counter[str] = Counter()
    for target, doc in zip(
        targets,
        nlp.pipe((target["text"] for target in targets), batch_size=args.batch_size),
        strict=True,
    ):
        overlapping_entities = [
            entity
            for entity in doc.ents
            if entity.start_char < target["token_end"] and entity.end_char > target["token_start"]
        ]
        overlapping_tokens = sorted(
            (
                token
                for token in doc
                if token.idx < target["token_end"]
                and token.idx + len(token) > target["token_start"]
            ),
            key=lambda token: (
                -(
                    min(token.idx + len(token), target["token_end"])
                    - max(token.idx, target["token_start"])
                ),
                token.i,
            ),
        )
        category = target_type(overlapping_entities, overlapping_tokens)
        target_types[category] += 1

    report = {
        "target_type_percentages": {
            category: percentage(count, len(targets))
            for category, count in target_types.most_common()
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
