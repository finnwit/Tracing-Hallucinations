"""Diagnostic: which tokens the model was choosing between at the hallucinated slot.

Takes the same example circuit_tracing.py would attribute, cuts the generation
right before the first hallucinated token, and prints the base model's top-k
next-token candidates there (no transcoders - this is what the model actually
predicts). If one candidate is grounded in the context, it is the golden word
for a contrastive attribution run (circuit_tracing.golden_word).

Settings come from the ``inspect_logits`` section of the pipeline config.

    python Scripts/inspect_logits.py
    python Scripts/inspect_logits.py --config configs/palma.yaml
    Written by ChatGPT 5.6 SOL : OpenAI. (2026). ChatGPT (GPT-5.6 Sol version) [Large language model]. https://chat.openai.com/chat
    Additional review and maintenance by OpenAI Codex on 2026-08-15.
    OpenAI. (2026). Codex [AI coding agent]. https://developers.openai.com/codex
"""

from __future__ import annotations

import os

# Prevent transformers from loading TensorFlow/JAX backends on GPU nodes.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_JAX", "0")

from Scripts.common.config import Config, config_from_cli
from Scripts.common.config import model_key as config_model_key
from Scripts.common.examples import build_example
from Scripts.common.paths import RunLayout, resolve_paths


def load_model(cfg: Config):
    # Same huggingface_hub.model_info() stub as circuit_tracing.py: the
    # tokenizer load otherwise makes a live Hub call that crashes on
    # air-gapped compute nodes (huggingface/transformers#43200).
    import huggingface_hub
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class _NoTagsModelInfo:
        tags = None

    huggingface_hub.model_info = lambda *_args, **_kwargs: _NoTagsModelInfo()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)

    print(f"Loading {cfg.model.name}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=getattr(torch, cfg.model.dtype),
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def main() -> None:
    cfg = config_from_cli(__doc__)
    inspect = cfg.inspect_logits
    layout = RunLayout(cfg)

    if inspect.user_prompt_index is None or inspect.answerable is None:
        raise SystemExit(
            "Set inspect_logits.user_prompt_index and inspect_logits.answerable."
        )

    in_path = resolve_paths(
        layout, inspect, pipeline_path=layout.token_annotations
    ).pipeline_path
    example = build_example(
        in_path,
        inspect.user_prompt_index,
        inspect.answerable,
        config_model_key(cfg),
        inspect.target_token_offset,
    )

    # Everything above resolves without the GPU stack, so a bad config or a
    # missing example is reported on a login node instead of behind an import
    # error for torch.
    import torch

    tokenizer, model, device = load_model(cfg)
    target_token = tokenizer.decode([example.target_token_id])
    print(f"Example:      {example.example_id} ({example.model_key})")
    print(
        f"Target token: {target_token!r} (id {example.target_token_id}, "
        f"token {example.target_token_index}, offset {inspect.target_token_offset})"
    )
    print(f"Cut from:     {example.generated_text!r}")
    print()

    input_ids = tokenizer(example.trace_prompt, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits = model(input_ids.to(device)).logits[0, -1].float().cpu()
    probs = torch.softmax(logits, dim=-1)

    top = torch.topk(probs, inspect.top_k)
    print(f"Top {inspect.top_k} next tokens after the trace prompt:")
    print(f"{'rank':>4}  {'prob':>10}  {'logit':>8}  {'id':>8}  token")
    for rank, (prob, token_id) in enumerate(zip(top.values, top.indices), start=1):
        token_id = int(token_id)
        marker = "  <-- hallucinated token" if token_id == example.target_token_id else ""
        print(
            f"{rank:>4}  {prob.item():>10.6f}  {logits[token_id].item():>8.3f}  "
            f"{token_id:>8}  {tokenizer.decode([token_id])!r}{marker}"
        )

    # The hallucinated token may sit outside the top k, in which case the table
    # above does not say how strongly it won - so report its rank explicitly.
    rank = int((probs > probs[example.target_token_id]).sum().item()) + 1
    print()
    print(
        f"Hallucinated token {target_token!r}: "
        f"prob={probs[example.target_token_id].item():.6f} "
        f"logit={logits[example.target_token_id].item():.3f} rank={rank}"
    )


if __name__ == "__main__":
    main()
