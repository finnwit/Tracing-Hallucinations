""" Create target for grounded examples with same SpaCy split
"""

from __future__ import annotations

from spacy.tokens import Doc
from tqdm import tqdm
import spacy

from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl, write_jsonl
from Scripts.common.paths import load_step, resolve_paths


def main() -> None:
    cfg, step, layout = load_step(__file__, __doc__)
    model = config_model_key(cfg)

    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.token_annotations,
        output_path=layout.target_grounded,
    )
    pipeline_path, output_path = paths.pipeline_path, paths.output_path

    try:
        nlp = spacy.load(step.spacy_model)
    except OSError as error:
        raise SystemExit(
            f"spaCy model {step.spacy_model!r} is unavailable. Install it with:\n"
            f"  uv run python -m spacy download {step.spacy_model}"
        ) from error

    records = read_jsonl(pipeline_path)
    hallucinated_records = [r for r in records if bool(r["responses"][model]["hallucinated"])]
    grounded_records = [r for r in records if not bool(r["responses"][model]["hallucinated"])]


    doc_cache: dict[int, Doc] = {}

    def doc_for(example: dict) -> Doc:
        key = id(example)
        doc = doc_cache.get(key)
        if doc is None:
            doc = nlp(example["generated_text"])
            doc_cache[key] = doc
        return doc

    def is_targeted(example_search: dict) -> bool:
        return example_search["annotate_tokens"].get("verdict") == "targeted"

    def find_counterpart(hallucination_index: int,hallucination_type: str,hallucination_length: int,example_key: tuple[int, bool]) -> bool:
      
        position_fraction = hallucination_index / hallucination_length if hallucination_length else 0.0

        for tolerance in step.percentage:
            for record_search in grounded_records:
                example_search = record_search["responses"][model]
                if is_targeted(example_search):
                    continue
                grounded_length = len(example_search["annotate_tokens"]["token_labels"])
                if grounded_length == 0:
                    continue

                center = position_fraction * grounded_length
                radius = tolerance * grounded_length
                window_start = max(0, int(center - radius))
                window_end = min(grounded_length, int(center + radius) + 1)
                doc = doc_for(example_search)
                tokens = [
                    [start, end, example_search["generated_text"][start:end]]
                    for start, end in example_search["annotate_tokens"]["token_offsets"]
                ]
                possible_tokens = tokens[window_start:window_end]

                for token in possible_tokens:
                    for token_type in doc:
                        if (
                            token[0] != token_type.idx
                            or token[1] != token_type.idx + len(token_type.text)
                        ):
                            continue
                        entities = [
                            entity
                            for entity in doc.ents
                            if entity.start_char < token_type.idx + len(token_type.text)
                            and entity.end_char > token_type.idx
                        ]
                        candidate_type = (
                            f"ENTITY_{entities[0].label_}" if entities else f"POS_{token_type.pos_}"
                        )
                        if candidate_type == hallucination_type:
                            example_search["annotate_tokens"]["target_token"] = {
                                "start": token[0],
                                "end": token[1],
                                "text": token[2],
                            }
                            example_search["annotate_tokens"]["verdict"] = "targeted"
                            example_search["annotate_tokens"]["hall_counterpart"] = example_key
                            example_search["annotate_tokens"]["radius"]=radius
                            return True
        return False


    pbar = tqdm(total=len(grounded_records), desc="Targeting grounded examples", unit="match")
    made_progress = True

    no_target_found = set()

    while made_progress and any(not is_targeted(r["responses"][model]) for r in grounded_records):
        made_progress = False
        for record in hallucinated_records:
            record_key = (record["user_prompt_index"], record["answerable"])
            if record_key in no_target_found:
                continue
            example = record["responses"][model]
            hallucination_type = example["hallucination_spans"][0]["start_word_type"]
            hallucination_labels = example["annotate_tokens"]["token_labels"]
            hallucination_index = hallucination_labels.index(1)
            if find_counterpart(hallucination_index, hallucination_type, len(hallucination_labels), record_key):
                made_progress = True
                pbar.update(1)
            else:
                no_target_found.add(record_key)
    pbar.close()

    layout.snapshot_config()
    write_jsonl(output_path, records)


if __name__ == "__main__":
    main()
