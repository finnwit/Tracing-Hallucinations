"""Map verified hallucination spans to token-level labels.

    python Scripts/annotate_tokens.py
    python Scripts/annotate_tokens.py --config configs/palma.yaml
    This script has been programmed with the help of Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
"""

from __future__ import annotations

import copy
from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import read_jsonl, resolve_model_key, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.verifier import taxonomy_ragognizer as taxonomy

EOT_SUFFIX = "<|im_end|>"
CATEGORIES = taxonomy.SPAN_CATEGORIES


def exact_spans(response: dict) -> list[dict]:
    return [span for span in response["hallucination_spans"] or [] if span["span_found"]]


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

    text = response["generated_text"]
    if text.endswith(EOT_SUFFIX):
        text = text[: -len(EOT_SUFFIX)]

    spans = exact_spans(response)
    hallucinated = bool(response["hallucinated"])
    if hallucinated and not spans:
        return None

    token_data = label_tokens(tokenizer, text, spans)

    if hallucinated:
        verdict = "hallucinated"
    elif response["clueless"]:
        verdict = "clueless"
    else:
        verdict = "grounded"

    # Keep the record exactly as it came in - including every other model's
    # response and every field the verifier stage attached - and just hang
    # this stage's output off the model's response under "annotate_tokens".
    result = copy.deepcopy(record)
    result["responses"][model_key]["annotate_tokens"] = {
        "verdict": verdict,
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
        response = record["responses"].get(model_key)
        if response is None or response["hallucinated"] is None:
            continue
        if response["label_undecidable"]:
            continue

        annotated = annotate_record(record, response, model_key, tokenizer)
        if annotated is None:
            continue

        output.append(annotated)

    layout.snapshot_config()
    write_jsonl(output_path, output)

if __name__ == "__main__":
    main()
