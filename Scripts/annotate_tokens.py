"""Map verified hallucination spans to token-level labels.

    python Scripts/annotate_tokens.py
    python Scripts/annotate_tokens.py --config configs/palma.yaml
    This script has been programmed with the help of Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
"""

from __future__ import annotations

import json
from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import read_jsonl, resolve_model_key, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.verifier import taxonomy

EOT_SUFFIX = "<|im_end|>"
CATEGORIES = taxonomy.SPAN_CATEGORIES


def exact_spans(response: dict, text: str) -> list[dict]:
    all_spans = response.get("hallucination_spans") or []
    spans = []
    for span in all_spans:
        if not span.get("span_found"):
            continue

        category = span.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"unknown span category: {category!r}")

        start = span.get("start")
        end = span.get("end")
        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"span [{start}, {end}) is outside a {len(text)}-character answer"
            )
        if text[start:end] != span.get("text"):
            raise ValueError(
                f"span text does not match generated_text at [{start}, {end})"
            )
        spans.append(span)

    return spans


def label_tokens(
    tokenizer: Any, text: str, spans: list[dict]
) -> dict[str, Any]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    binary = [0] * len(offsets)
    category_labels = {category: [0] * len(offsets) for category in CATEGORIES}

    for span in spans:
        start, end = span["start"], span["end"]
        for index, (token_start, token_end) in enumerate(offsets):
            if token_end > start and token_start < end:
                binary[index] = 1
                category_labels[span["category"]][index] = 1

    return {
        "token_ids": token_ids,
        "token_offsets": [list(offset) for offset in offsets],
        "token_labels": binary,
        "token_category_labels": category_labels,
    }


def annotate_record(
    record: dict,
    response: dict,
    model_key: str,
    tokenizer: Any,
) -> dict | None:

    text = response.get("generated_text") or ""
    if text.endswith(EOT_SUFFIX):
        text = text[: -len(EOT_SUFFIX)]

    spans = exact_spans(response, text)
    hallucinated = bool(response["hallucinated"])
    if hallucinated and not spans:
        return None

    token_data = label_tokens(tokenizer, text, spans)
    answerable = "answerable" if record.get("answerable") else "unanswerable"

    if hallucinated:
        verdict = "hallucinated"
    elif response.get("clueless"):
        verdict = "clueless"
    else:
        verdict = "grounded"

    result = {
        "example_id": (
            f"{record.get('split', 'train')}-"
            f"{record['user_prompt_index']}-{answerable}"
        ),
        "dataset": record.get("dataset"),
        "split": record.get("split", "train"),
        "user_prompt_index": record.get("user_prompt_index"),
        "answerable": bool(record.get("answerable")),
        "model_key": model_key,
        "verifier_model": response.get("verifier_model"),
        "verifier_taxonomy": response.get("verifier_taxonomy"),
        "verifier_prompt_version": response.get("verifier_prompt_version"),
        "verdict": verdict,
        "clueless": bool(response.get("clueless")),
        "generated_text": text,
        "spans": spans,
        **token_data,
    }
    return result


def main() -> None:
    cfg = config_from_cli(__doc__)
    layout = RunLayout(cfg)
    input_path = layout.pick(
        cfg.annotate_tokens.pipeline_path,
        layout.verified(
            cfg.verify.model,
            taxonomy.NAME,
            taxonomy.VERSION,
        ),
    )
    output_path = layout.pick(
        cfg.annotate_tokens.output_path,
        layout.token_annotations,
    )

    records = read_jsonl(input_path)
    if not records:
        raise SystemExit(f"no records in {input_path}")
    model_key = resolve_model_key(records, cfg.get("model_key"))

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)

    output = []

    for record in records:
        response = (record.get("responses") or {}).get(model_key)
        if response is None or response.get("hallucinated") is None:
            continue
        if response.get("label_undecidable"):
            continue

        annotated = annotate_record(record, response, model_key, tokenizer)
        if annotated is None:
            continue

        output.append(annotated)

    layout.snapshot_config()
    write_jsonl(output_path, output)

if __name__ == "__main__":
    main()
