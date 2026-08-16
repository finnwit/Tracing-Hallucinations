"""Map verified hallucination spans to token-level labels.

    python Scripts/annotate_tokens.py
    python Scripts/annotate_tokens.py --config configs/palma.yaml
    This script has been programmed with the help of Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
    Additional review and maintenance by OpenAI Codex on 2026-08-15.
    OpenAI. (2026). Codex [AI coding agent]. https://developers.openai.com/codex
"""

from __future__ import annotations

from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.common.utils import clean_generated_text, line_len
from Scripts.verifier import taxonomy_ragognizer as taxonomy
from Scripts.common.llm import LLM
from tqdm import tqdm

CATEGORIES = taxonomy.SPAN_CATEGORIES


def label_tokens(llm: LLM, text: str, spans: list[dict]) -> dict[str, Any]:
    encoded = llm.tokenize(text)
    token_ids = list(encoded["input_ids"])
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    binary = [0] * len(offsets)

    # for taxonomy with diff categories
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


def annotate_record(record: dict, response: dict, model_key: str, llm: LLM) -> dict | None:

    text = clean_generated_text(response["generated_text"])

    spans = [span for span in response["hallucination_spans"] if span["span_found"]]

    hallucinated = bool(response["hallucinated"])
    if hallucinated and not spans:
        return None

    token_data = label_tokens(llm, text, spans)

    if hallucinated:
        verdict = "hallucinated"
    elif response["clueless"]:
        verdict = "clueless"
    else:
        verdict = "grounded"
    record["responses"][model_key]["annotate_tokens"] = {
        "verdict": verdict,
        "generated_text": text,
        "spans": spans,
        **token_data,
    }
    return record


def main() -> None:
    #config
    cfg = config_from_cli(__doc__)

    #paths
    layout = RunLayout(cfg)
    input_path = layout.pick(cfg.annotate_tokens.pipeline_path, layout.verified( cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
    )
    output_path = layout.pick(cfg.annotate_tokens.output_path,layout.token_annotations)
    # The key generate.py wrote the responses under.
    model_key = cfg.model.name.split("/")[1]

    # Only the tokenizer is needed here; the spans come from the verified file.
    llm = LLM(cfg, only_tokenizer=True)

    pbar = tqdm(total=line_len(input_path), desc="Annotating", unit="record")

    def annotated():
        skipped = 0
        annotated_count = 0
        try:
            for record in iter_jsonl(input_path):
                response = record["responses"].get(model_key)
                if response is None or response.get("hallucinated") is None:
                    skipped += 1
                    pbar.update(1)
                    continue
                result = annotate_record(record, response, model_key, llm)
                if result is None:
                    # Hallucinated, but no span was located in the text.
                    skipped += 1
                else:
                    annotated_count += 1
                    yield result
                pbar.update()
                pbar.set_postfix(annotated=annotated_count, skipped=skipped)
        finally:
            pbar.close()

    layout.snapshot_config()
    write_jsonl(output_path, annotated())


if __name__ == "__main__":
    main()
