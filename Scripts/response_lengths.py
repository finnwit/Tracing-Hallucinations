"""Response lengths of the verified Qwen3-4B responses.

Streams the verified file and writes one CSV row per labelled response: length in
model tokens, words, characters and sentences, and the response-level label.

    python Scripts/response_lengths.py
    python Scripts/response_lengths.py --config configs/palma.yaml
"""

from __future__ import annotations

import csv
import json

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.verifier import taxonomy_ragognizer as taxonomy


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
        output_path=layout.response_lengths,
    )
    model_key = config_model_key(cfg)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"model:  {cfg.model.name} key={model_key}")
    print(f"in:     {paths.pipeline_path}")
    print(f"out:    {paths.output_path}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, local_files_only=True)

    layout.snapshot_config()
    paths.output_path.parent.mkdir(parents=True, exist_ok=True)

    with paths.pipeline_path.open(encoding="utf-8") as fh, \
            paths.output_path.open("w", newline="", encoding="utf-8") as fo:
        writer = csv.writer(fo)
        writer.writerow(["user_prompt_index", "split", "answerable", "hallucinated",
                         "n_tokens", "n_words", "n_chars", "n_sentences"])
        n_records = n_unlabeled = 0
        for line in fh:
            record = json.loads(line)
            for key, response in record["responses"].items():
                if model_key and key != model_key:
                    continue
                label = response.get("hallucinated")
                if label is None:
                    n_unlabeled += 1
                    continue
                text = response.get("generated_text") or ""
                writer.writerow([
                    record.get("user_prompt_index"),
                    record.get("split"),
                    record.get("answerable"),
                    int(bool(label)),
                    len(tokenizer.encode(text, add_special_tokens=False)),
                    len(text.split()),
                    len(text),
                    len(response.get("sentence_data") or []),
                ])
            n_records += 1
    print(f"{n_records} records -> {paths.output_path} ({n_unlabeled} responses without a label)")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
