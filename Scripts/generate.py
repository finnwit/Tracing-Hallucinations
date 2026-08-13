"""Generate model answers for the configured dataset."""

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

    pbar = tqdm(total=len(all_prompts), desc=str(llm))


    with out_path.open("a", encoding="utf-8") as file:
        for dataset_chunk in stream_dataset(cfg.dataset.name, cfg.dataset.split):
            key = (
                cfg.dataset.split,
                dataset_chunk.get("user_prompt_index"),
                bool(dataset_chunk.get("answerable")),
            )
            if key in done:
                continue

            generated, prompt = model.generate_text(dataset_chunk["rag_prompt"])

            # Upstream searches from 0 for every sentence, so a repeated sentence
            # ("I don't know.", list boilerplate) resolves to its first occurrence
            # and cum_concat then builds a truncated prefix. Search from a cursor.
            # sentence_split strips and round-trips the enumeration placeholders,
            # so a sentence is not guaranteed to be a literal substring; drop the
            # ones that are not, from both lists, since cum_concat pairs them by
            # position.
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
                cfg.dataset.split,
                internal_states
            )
            append_jsonl(out_path, record, file)
            pbar.update()
        
    # Stop process bar
    pbar.refresh()
    pbar.close()
if __name__ == "__main__":
    main()
