"""
Step 1: Generate outputs from model to annotate
"""

from typing import Any
from Scripts.common.config import config_from_cli
from Scripts.common.io import append_jsonl, existing_keys
from Scripts.common.paths import RunLayout

def stream_dataset (dataset: str, split: str):
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True)
    return ds

def load_model(model_name: str, dtype: str):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=getattr(torch, dtype), device_map="auto"
    )
    model.eval()
    return tokenizer, model

def build_prompt(dataset_chunk: dict[str, Any], tokenizer) -> str:
    # enable_thinking = False
    return tokenizer.apply_chat_template(
        dataset_chunk["rag_prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def gen_text(prompt: str, max_new_tokens: int, model, tokenizer) -> str:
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

    return tokenizer.decode(output_ids[0][model_inputs["input_ids"].shape[1]:], skip_special_tokens=False)


def build_output(
    dataset_data: dict[str, Any],
    gen_text: str,
    prompt: str,
    model_name: str,
    max_new_tokens: int,
):

    d = dataset_data.get("details")
    chunks = d.get("answerable_chunks")
    chunk = chunks[d.get("source_chunk_index")]

    return {
        "user_prompt_index": dataset_data.get("user_prompt_index"),
          "answerable": bool(dataset_data.get("answerable")),
          "user_prompt": dataset_data.get("user_prompt"),
          "documents": dataset_data.get("documents"),
          "category": dataset_data.get("category"),
          "golden_answer": dataset_data.get("responses").get("golden_answer"),
          "necessary_chunk": {
                "title": chunk.get("suitable_article_title", ""),
                "text": chunk["text"],
                "passage_index": chunk.get("passage_index"),
                "source_chunk_index": i,
          },
        "rag_prompt": dataset_data.get("rag_prompt"),
        "response": {
            model_name : {
                "generated_text": gen_text,
                "prompt": prompt,
                "model_name": model_name,
                "max_new_tokens": max_new_tokens,
            }
        }
    }

def main() -> None:
    cfg = config_from_cli()
    layout = RunLayout(cfg)

    out_path = layout.pick(cfg.generate.output_path, layout.generated)
    tokenizer, model = load_model(cfg.model.name, cfg.model.dtype)

    done = existing_keys(out_path)

    with out_path.open("a", encoding="utf-8") as file:
        for dataset_chunk in stream_dataset(cfg.dataset.name, cfg.dataset.split):
            key = (cfg.dataset.split, dataset_chunk.get("user_prompt_index"), bool(dataset_chunk.get("answerable")))
            if key in done:
                continue

            prompt = build_prompt(dataset_chunk, tokenizer)

            gen = gen_text(prompt, cfg.generate.max_new_tokens, model, tokenizer)
            append_jsonl(out_path, build_output (dataset_chunk, gen, prompt, cfg.model.name, cfg.generate.max_new_tokens ),file)


if __name__ == "__main__":
    main()