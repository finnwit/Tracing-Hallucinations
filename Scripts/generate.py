"""Generate model answers for the configured dataset.

    The trait fields in build_output (chunk_chars_total, chunk_chars_mean,
    template_settings, template_sample_log) were added with the help of
    Claude Opus 5 (Large language model) Anthropic. (2026). https://claude.ai
"""

from typing import Any

from tqdm import tqdm

from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import append_jsonl, existing_keys
from Scripts.common.llm import LLM
from Scripts.common.paths import load_step, resolve_paths
from Scripts.common.utils import cum_concat, sentence_split


def load_dataset(dataset: str,seed: int):
    import random

    from datasets import DatasetDict, load_dataset

    dataset = load_dataset(dataset)

    # Dataset size bad split .4/.6
    all_prompt_index= sorted(set(dataset["test"]["user_prompt_index"]))
    random.Random(seed).shuffle(all_prompt_index)

    # make test new train and vice-versa. Split new train (hf test) into .5/.1 and test is .5
    n = len(all_prompt_index)
    n_test= round(n*5/6)

    train_index= set(all_prompt_index[:n_test])
    val_index= set(all_prompt_index[n_test:])

    # keep train and test distinct for no document overlap
    return DatasetDict({
        "test": dataset["train"],
        "validation": dataset["test"].filter(lambda row: row["user_prompt_index"] in val_index),
        "train": dataset["test"].filter(lambda row: row["user_prompt_index"] in train_index)
    })
    


def build_output(
    dataset_data: dict[str, Any], gen_text: str, prompt: str, model_name: str,
    max_new_tokens: int, dataset_name: str, split: str, internal_states,
    model_key: str,
) -> dict[str, Any]:


    details = dataset_data.get("details")
    chunks = details.get("answerable_chunks")

    #index of what doc had right answers
    source_chunk_index = details.get("source_chunk_index")
    chunk = chunks[source_chunk_index]

    #strings not filled always
    necessary_chunk = {"passage_index": chunk.get("passage_index", ""), "suitable_article_index": chunk.get("suitable_article_index", ""),   "suitable_article_title": chunk.get("suitable_article_title", ""),"text": chunk.get("text", ""), "source_chunk_index": source_chunk_index}

    prompt_chunks = details.get("answerable_chunks") if bool(dataset_data.get("answerable")) else (details.get("unanswerable_chunks") or [])

    #safe prompt data
    chunk_chars = [len(chunk.get("text")) for chunk in prompt_chunks]
    template_details = details.get("template_details") or {}

    source_responses = dataset_data.get("responses") or {}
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
        "chunk_chars_mean": round(sum(chunk_chars) / len(chunk_chars)),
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
        "necessary_chunk": necessary_chunk,
    }
    return record


def main() -> None:

    cfg, step, layout = load_step(__file__, __doc__)
    # The head of the pipeline: its input is dataset.name, not a file, so this is
    # the one step with no pipeline_path.
    paths = resolve_paths(layout, step, output_path=layout.generated)
    out_path = paths.output_path
    model_key = config_model_key(cfg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()

    model = cfg.model
    llm = LLM(cfg)
    done = existing_keys(out_path)
    dataset = load_dataset(cfg.dataset.name, step.split_seed)

    with out_path.open("a", encoding="utf-8") as file:
        for split, dataset_split in dataset.items():
            pbar = tqdm(total=len(dataset_split),initial=min(len(done), len(dataset_split)),desc=f"Generating {split}",unit="prompt")
            # train, test, val
            for dataset_chunk in dataset_split:
                

                key = (
                    dataset_chunk.get("user_prompt_index"),
                    bool(dataset_chunk.get("answerable")),
                )
                if key in done:
                    continue

                generated, prompt = llm.generate_text(dataset_chunk["rag_prompt"])

    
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

                        internal_states.append({"target": None, "cum_sentence": llm_output, "internal_states": llm.get_internal_states(dataset_chunk["rag_prompt"], llm_output)})

                except RuntimeError as err:
                    # Do not lose the record silently: an OOM on one long answer
                    # used to vanish from the run with nothing in the log.
                    print(f"[SKIP] {key}: {err}", flush=True)
                    pbar.update()
                    continue
                

                record = build_output(
                    dataset_chunk, generated, prompt, model.name, model.max_new_tokens,
                    cfg.dataset.name, split, internal_states, model_key,
                )
                append_jsonl(out_path, record, file)
                pbar.update()
        
    # Stop process bar
    pbar.refresh()
    pbar.close()


if __name__ == "__main__":
    main()