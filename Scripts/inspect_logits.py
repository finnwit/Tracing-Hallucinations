"""Diagnostic: next-token probability distribution at the first hallucinated token.

Loads the same example circuit_trace.py would attribute, truncates the
generation right before the hallucinated token, and prints the top-k
next-token probabilities of the base model (no transcoders) at that point.
Each top-k token is greedily continued for a few tokens so the alternative
completions are readable, making it easy to spot whether one of the model's
own candidate continuations is grounded in the context - that candidate's
first token is then the golden word for a contrastive attribution run.

Settings come from the ``inspect_logits`` section of the pipeline config. The
input defaults to this run's step-2 verified JSONL.

    python Scripts/inspect_logits.py
    python Scripts/inspect_logits.py --config configs/palma.yaml
    Written by ChatGPT 5.6 SOL : OpenAI. (2026). ChatGPT (GPT-5.6 Sol version) [Large language model]. https://chat.openai.com/chat
"""

import json
import os
from typing import Any

# Prevent transformers from loading TensorFlow/JAX backends on GPU nodes.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_JAX", "0")

from Scripts import circuit_trace as step4
from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout
from Scripts.verifier import taxonomy


def token_stats(probs, logits, token_id: int) -> dict:
    prob = probs[token_id].item()
    rank = int((probs > probs[token_id]).sum().item()) + 1
    return {"prob": prob, "logit": logits[token_id].item(), "rank": rank}


def load_all_examples(pipeline_path, configured_model_key: str | None) -> list[Any]:
    """Every record in pipeline_path with at least one locatable hallucination
    span, turned into a step4.Example. Mirrors step4.load_example's per-record
    logic, applied to the whole file instead of a single
    user_prompt_index/answerable pair."""
    examples = []
    for rec in read_jsonl(pipeline_path):
        try:
            model_key, resp = step4._response_for_record(rec, configured_model_key)
        except ValueError:
            continue

        prompt = resp.get("prompt")
        if not prompt:
            continue

        spans = step4._locatable_spans(resp, resp["generated_text"])
        if not spans:
            continue

        answerable_value = bool(rec["answerable"])
        answerable = "answerable" if answerable_value else "unanswerable"
        examples.append(
            step4.Example(
                example_id=f"{rec.get('split', 'train')}-{rec['user_prompt_index']}-{answerable}",
                split=rec.get("split", "train"),
                user_prompt_index=rec["user_prompt_index"],
                answerable=answerable_value,
                model_key=model_key,
                prompt=prompt,
                context=rec.get("documents_str", ""),
                generated_text=resp["generated_text"],
                golden_answer=rec.get("reference_answer"),
                spans=spans,
            )
        )
    return examples


def load_model(cfg: Config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Same huggingface_hub.model_info() stub as circuit_trace.py: the
    # tokenizer load otherwise makes a live Hub call that crashes on
    # air-gapped compute nodes (huggingface/transformers#43200).
    import huggingface_hub

    class _NoTagsModelInfo:
        tags = None

    huggingface_hub.model_info = lambda *_args, **_kwargs: _NoTagsModelInfo()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)

    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=getattr(torch, cfg.model.dtype),
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def inspect_example(
    example: Any,
    tokenizer: Any,
    model: Any,
    device: str,
    inspect: Config,
    verbose: bool = True,
) -> dict:
    import torch

    span = example.spans[0]
    alignment = step4.locate_target_token(
        tokenizer=tokenizer,
        generated_text=example.generated_text,
        span=span,
    )
    trace_prompt = example.prompt + example.generated_text[: alignment["token_start"]]
    target_token = alignment["token_text"]

    if verbose:
        print(f"Example: {example.example_id}")
        print(f"Hallucinated span: {span.get('text')!r} ({span.get('category')})")
        print(f"Target token: {target_token!r} (id {alignment['token_id']})")
        print(f"Generated continuation being cut: {example.generated_text!r}")
        print()

    input_ids = tokenizer(trace_prompt, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        logits = model(input_ids).logits[0, -1].float().cpu()
    probs = torch.softmax(logits, dim=-1)

    top = torch.topk(probs, inspect.top_k)
    if verbose:
        print(f"Top {inspect.top_k} next tokens after the trace prompt:")
        print(f"{'rank':>4}  {'prob':>10}  {'logit':>8}  {'id':>8}  token")

    top_k_results = []
    for rank, (prob, token_id) in enumerate(zip(top.values, top.indices), start=1):
        token_id = int(token_id)
        token_text = tokenizer.decode([token_id])
        is_hallucinated = token_id == alignment["token_id"]
        if verbose:
            marker = "  <-- hallucinated token" if is_hallucinated else ""
            print(
                f"{rank:>4}  {prob.item():>10.6f}  {logits[token_id].item():>8.3f}  "
                f"{token_id:>8}  {token_text!r}{marker}"
            )
        top_k_results.append(
            {
                "rank": rank,
                "prob": prob.item(),
                "logit": logits[token_id].item(),
                "token_id": token_id,
                "token_text": token_text,
                "is_hallucinated_token": is_hallucinated,
            }
        )
    if verbose:
        print()

    stats = token_stats(probs, logits, alignment["token_id"])
    if verbose:
        print(
            f"Hallucinated token {target_token!r}: "
            f"prob={stats['prob']:.6f} logit={stats['logit']:.3f} rank={stats['rank']}"
        )

    continuations = []
    if inspect.continue_tokens > 0:
        if verbose:
            print()
            print(
                f"Greedy continuation of each candidate "
                f"({inspect.continue_tokens} tokens):"
            )
        for rank, token_id in enumerate(top.indices, start=1):
            token_id = int(token_id)
            forced = torch.cat(
                [input_ids, torch.tensor([[token_id]], device=input_ids.device)],
                dim=1,
            )
            with torch.no_grad():
                continued = model.generate(
                    forced,
                    max_new_tokens=inspect.continue_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            completion = tokenizer.decode(
                continued[0, input_ids.shape[1] :], skip_special_tokens=False
            )
            continuations.append({"rank": rank, "completion": completion})
            if verbose:
                print(f"{rank:>4}  {completion!r}")

    return {
        "example_id": example.example_id,
        "hallucinated_span": span.get("text"),
        "span_category": span.get("category"),
        "target_token": target_token,
        "target_token_id": alignment["token_id"],
        "generated_text": example.generated_text,
        "trace_prompt": trace_prompt,
        "top_k": top_k_results,
        "hallucinated_token_stats": stats,
        "continuations": continuations,
    }


def generate_single(
    cfg: Config,
    pipeline_path,
) -> None:
    inspect = cfg.inspect_logits
    example = step4.load_example(
        pipeline_path,
        inspect.user_prompt_index,
        inspect.answerable,
        cfg.get("model_key"),
        cfg.dataset.split,
    )
    tokenizer, model, device = load_model(cfg)
    inspect_example(example, tokenizer, model, device, inspect, verbose=True)


def loop(cfg: Config, input_path, output_path) -> None:
    inspect = cfg.inspect_logits
    output_path.parent.mkdir(parents=True, exist_ok=True)

    examples = load_all_examples(input_path, cfg.get("model_key"))
    print(
        f"Found {len(examples)} hallucinated example(s) with a locatable span "
        f"in {input_path}"
    )
    if not examples:
        return

    tokenizer, model, device = load_model(cfg)

    results = []
    for i, example in enumerate(examples, start=1):
        try:
            result = inspect_example(
                example, tokenizer, model, device, inspect, verbose=False
            )
            stats = result["hallucinated_token_stats"]
            print(
                f"[{i}/{len(examples)}] {example.example_id}: "
                f"target={result['target_token']!r} rank={stats['rank']} "
                f"prob={stats['prob']:.4f}",
                flush=True,
            )
        except Exception as e:
            print(f"[{i}/{len(examples)}] {example.example_id}: [ERROR] {e}", flush=True)
            result = {"example_id": example.example_id, "error": str(e)}
        results.append(result)

        if i % inspect.save_interval == 0 or i == len(examples):
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"  -> Saved ({i}/{len(examples)}) to {output_path}", flush=True)

    print(f"Done. Wrote {len(results)} result(s) to {output_path}")


def main() -> None:
    cfg = config_from_cli(__doc__)
    inspect = cfg.inspect_logits
    layout = RunLayout(cfg)
    verified_path = layout.verified(
        cfg.verify.model,
        taxonomy.NAME,
        taxonomy.VERSION,
    )
    pipeline_path = layout.pick(inspect.pipeline_path, verified_path)

    if inspect.top_k <= 0:
        raise SystemExit("inspect_logits.top_k must be positive.")
    if inspect.continue_tokens < 0:
        raise SystemExit("inspect_logits.continue_tokens must be non-negative.")
    if inspect.save_interval <= 0:
        raise SystemExit("inspect_logits.save_interval must be positive.")

    if inspect.whole_dataset_hallu:
        input_path = layout.pick(inspect.input_path, pipeline_path)
        output_path = layout.pick(inspect.output_path, layout.inspect_logits)
        layout.snapshot_config()
        loop(cfg, input_path, output_path)
    else:
        if inspect.user_prompt_index is None or inspect.answerable is None:
            raise SystemExit(
                "Set inspect_logits.user_prompt_index and inspect_logits.answerable "
                "in the config."
            )
        generate_single(cfg, pipeline_path)


if __name__ == "__main__":
    main()
