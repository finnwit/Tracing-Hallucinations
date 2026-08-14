"""Generate model answers for the configured dataset."""

import hashlib
from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import append_jsonl, existing_keys
from Scripts.common.paths import RunLayout
from Scripts.common.utils import sentence_split, cum_concat
from Scripts.common.llm import LLM

from tqdm import tqdm


def stream_dataset(dataset: str, split: str):
    from datasets import load_dataset

    return load_dataset(dataset, split=split, streaming=True)


def assign_split(
    dataset_data: dict[str, Any],
    validation_fraction: float,
    split_seed: int,
) -> str:
    """Split a record into val or test, from its identity instead of its
    position, so reordering the JSONL never moves a record between the two."""
    key = (
        f"{dataset_data.get('user_prompt_index')}|"
        f"{bool(dataset_data.get('answerable'))}|{split_seed}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64
    return "val" if draw < validation_fraction else "test"


def build_output(
    dataset_data: dict[str, Any],
    gen_text: str,
    prompt: str,
    model_name: str,
    max_new_tokens: int,
    dataset_name: str,
    split: str,
    internal_states
) -> dict[str, Any]:
    details = dataset_data.get("details") or {}
    chunks = details.get("answerable_chunks") or []
    source_chunk_index = details.get("source_chunk_index")
    necessary_chunk = None
    if isinstance(source_chunk_index, int) and 0 <= source_chunk_index < len(chunks):
        chunk = chunks[source_chunk_index]
        necessary_chunk = {
            "title": chunk.get("suitable_article_title", ""),
            "text": chunk.get("text", ""),
            "passage_index": chunk.get("passage_index"),
            "source_chunk_index": source_chunk_index,
        }


    prompt_chunks = chunks if bool(dataset_data.get("answerable")) else (
        details.get("unanswerable_chunks") or []
    )
    chunk_chars = [len(chunk.get("text") or "") for chunk in prompt_chunks]
    template_details = details.get("template_details") or {}

    source_responses = dataset_data.get("responses") or {}
    model_key = model_name.rsplit("/", 1)[-1]
    record = {
        "dataset": dataset_name,
        "split": split,
        "user_prompt_index": dataset_data.get("user_prompt_index"),
        "answerable": bool(dataset_data.get("answerable")),
        "user_prompt": dataset_data.get("user_prompt"),
        "information_type": dataset_data.get("information_type"),
        "category": dataset_data.get("category"),
        "tags": dataset_data.get("tags"),
        "information_date": dataset_data.get("information_date"),
        "amount_of_chunks": details.get("amount_of_chunks"),
        "chunk_chars_total": sum(chunk_chars),
        "chunk_chars_mean": (
            round(sum(chunk_chars) / len(chunk_chars)) if chunk_chars else None
        ),
        "template_settings": template_details.get("settings"),
        "template_sample_log": template_details.get("sample_log"),
        "documents": dataset_data.get("documents"),
        "documents_str": dataset_data.get("documents_str"),
        "reference_answer": source_responses.get("golden_answer"),
        "rag_prompt": dataset_data.get("rag_prompt"),
        "responses": {
            model_key: {
                "generated_text": gen_text,
                "prompt": prompt,
                "model_name": model_name,
                "max_new_tokens": max_new_tokens,
                "sentence_data": internal_states
            },
        },
    }
    if necessary_chunk is not None:
        record["necessary_chunk"] = necessary_chunk
    return record


def main() -> None:
    cfg = config_from_cli()
    layout = RunLayout(cfg)

    model = LLM(cfg)

    out_path = layout.pick(cfg.generate.output_path, layout.generated)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()

    done = existing_keys(out_path)

    split_sizes = {"train": 1870, "test": 2780}
    pbar = tqdm(
        total=split_sizes.get(cfg.dataset.split),
        desc=f"Generating {cfg.dataset.split}",
    )

    with out_path.open("a", encoding="utf-8") as file:
        for dataset_chunk in stream_dataset(cfg.dataset.name, cfg.dataset.split):
            split = cfg.dataset.split
            if split == "test":
                split = assign_split(
                    dataset_chunk,
                    cfg.generate.validation_fraction,
                    cfg.generate.split_seed,
                )

            key = (
                split,
                dataset_chunk.get("user_prompt_index"),
                bool(dataset_chunk.get("answerable")),
            )
            if key in done:
                continue

            generated, prompt = model.generate_text(dataset_chunk["rag_prompt"])

 
            split_sentence = []
            sentence_start_indices = []
            cursor = 0
            for sent in sentence_split(generated):
                start = generated.find(sent, cursor)
                if start < 0:
                    continue
                split_sentence.append(sent)
                sentence_start_indices.append(start)
                cursor = start + len(sent)

            internal_states = []

            cum_sentences = cum_concat(generated, split_sentence, sentence_start_indices)
            try:
                for sent_i in range(len(cum_sentences)):
                    llm_output = cum_sentences[sent_i]

                    internal_states.append({"target": None, "cum_sentence": llm_output, "internal_states": model.get_internal_states(dataset_chunk["rag_prompt"], llm_output)})

            except RuntimeError as err:
                continue
            

            record = build_output(
                dataset_chunk,
                generated,
                prompt,
                cfg.model.name,
                cfg.model.max_new_tokens,
                cfg.dataset.name,
                split,
                internal_states
            )
            append_jsonl(out_path, record, file)
            pbar.update()
        
    # Stop process bar
    pbar.refresh()
    pbar.close()
if __name__ == "__main__":
    main()
