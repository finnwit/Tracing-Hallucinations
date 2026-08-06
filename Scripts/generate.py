"""Generate model answers for the configured dataset."""

from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import append_jsonl, existing_keys
from Scripts.common.paths import RunLayout


def stream_dataset(dataset: str, split: str):
    from datasets import load_dataset

    return load_dataset(dataset, split=split, streaming=True)


def load_model(model_name: str, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=getattr(torch, dtype), device_map="auto"
    )
    model.eval()
    return tokenizer, model


def build_prompt(dataset_chunk: dict[str, Any], tokenizer) -> str:
    return tokenizer.apply_chat_template(
        dataset_chunk["rag_prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_text(prompt: str, max_new_tokens: int, model, tokenizer) -> str:
    import torch

    model_inputs = tokenizer(prompt, return_tensors="pt")
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )

    generated_ids = output_ids[0][model_inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=False)


def build_output(
    dataset_data: dict[str, Any],
    gen_text: str,
    prompt: str,
    model_name: str,
    max_new_tokens: int,
    dataset_name: str,
    split: str,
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
            },
        },
    }
    if necessary_chunk is not None:
        record["necessary_chunk"] = necessary_chunk
    return record


def main() -> None:
    cfg = config_from_cli()
    layout = RunLayout(cfg)

    out_path = layout.pick(cfg.generate.output_path, layout.generated)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()
    tokenizer, model = load_model(cfg.model.name, cfg.model.dtype)

    done = existing_keys(out_path)

    with out_path.open("a", encoding="utf-8") as file:
        for dataset_chunk in stream_dataset(cfg.dataset.name, cfg.dataset.split):
            key = (
                cfg.dataset.split,
                dataset_chunk.get("user_prompt_index"),
                bool(dataset_chunk.get("answerable")),
            )
            if key in done:
                continue

            prompt = build_prompt(dataset_chunk, tokenizer)
            generated = generate_text(
                prompt, cfg.generate.max_new_tokens, model, tokenizer
            )
            record = build_output(
                dataset_chunk,
                generated,
                prompt,
                cfg.model.name,
                cfg.generate.max_new_tokens,
                cfg.dataset.name,
                cfg.dataset.split,
            )
            append_jsonl(out_path, record, file)


if __name__ == "__main__":
    main()
