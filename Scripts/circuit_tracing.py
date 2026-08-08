
from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import read_index
from Scripts.common.paths import RunLayout

import gc

import torch
from dataclasses import dataclass
from pathlib import Path


from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.utils import create_graph_files
from circuit_tracer.utils.demo_utils import (
    cleanup_cuda,
    get_top_features,
    get_unembed_vecs,
)

@dataclass
class Example:
    example_id: str
    user_prompt_index: int
    answerable: bool
    model_key: str
    prompt: str
    context: str
    generated_text: str
    golden_answer: str | None
    target_token_index: int
    target_token_id: int
    target_token_start: int
    hallucinated: bool



def _target_token_index(annotation: dict) -> int:
    """Index of the first hallucinated token, or the last token when the
    response has none (grounded/clueless verdicts have no flagged span)."""
    token_labels = annotation["token_labels"]
    if not token_labels:
        raise ValueError("no token labels for this req")
    for index, label in enumerate(token_labels):
        if label:
            return index
    return len(token_labels) - 1


def build_example(path: Path, user_prompt_index: int, answerable: bool, model_key:str) -> Example:
    record = read_index(path, user_prompt_index, answerable)
    model_key = model_key or next(iter(record["responses"]))
    response = record["responses"][model_key]
    annotation = response["annotate_tokens"]
    target_index = _target_token_index(annotation)
    suffix ="answerable" if answerable else "unanswerable"

    return Example(
        example_id=f"{user_prompt_index}-{suffix}",
        user_prompt_index=user_prompt_index,
        answerable=answerable,
        model_key=model_key,
        prompt=response["prompt"],
        context=record["documents_str"],
        generated_text=annotation["generated_text"],
        golden_answer=record["reference_answer"],
        target_token_index=target_index,
        target_token_id=annotation["token_ids"][target_index],
        target_token_start=annotation["token_offsets"][target_index][0],
        hallucinated=bool(response["hallucinated"])
    )





## Contr att logit


def _get_last_position_probs(model, prompt):
    """Get softmax probabilities at the last token position."""
    input_ids = model.ensure_tokenized(prompt)
    with torch.no_grad():
        logits, _ = model.get_activations(input_ids)
    return torch.softmax(logits.squeeze(0)[-1].float(), dim=-1)

def build_custom_diff_target(model, prompt, token_y, backend, idx_x):
    # CustomTarget

    tokenizer = model.tokenizer
    encoded_y = tokenizer.encode(token_y, add_special_tokens=False)
    if len(encoded_y) != 1:
        raise ValueError(
            f"golden_word {token_y!r} tokenizes to {len(encoded_y)} tokens; "
            "it must be the single token competing at this slot."
        )
    idx_y = encoded_y[0]
    token_x = tokenizer.decode([idx_x], skip_special_tokens=True)

    vec_x, vec_y = get_unembed_vecs(model, [idx_x, idx_y], backend)
    diff_vec = vec_x - vec_y

    probs = _get_last_position_probs(model, prompt)
    diff_prob = max((probs[idx_x] - probs[idx_y]).abs().item(), 1e-6)

    custom_target = CustomTarget(
        token_str=f"logit({token_x})-logit({token_y})",
        prob=diff_prob,
        vec=diff_vec,
    )

    return custom_target, {
        "target_prob": probs[idx_x].item(),
        "golden_prob": probs[idx_y].item(),
    }, idx_y


# load gen stack
def gen_model(model_name: str, transcoder_name: str, dtype: str, backend: str):
    import huggingface_hub
    from transformer_lens import loading_from_pretrained as tl_loading

    class _NoTagsModelInfo:
        tags = None

    huggingface_hub.model_info = lambda *_args, **_kwargs: _NoTagsModelInfo()
    if model_name not in tl_loading.OFFICIAL_MODEL_NAMES:
        tl_loading.OFFICIAL_MODEL_NAMES.append(model_name)

    return ReplacementModel.from_pretrained(
        model_name,
        transcoder_name,
        dtype=getattr(torch, dtype),
        backend=backend,
        trust_remote_code=True,
    )


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)

    trace = cfg.circuit_tracing
    model_key = cfg.model_key
    model_cfg = cfg.model

    # Paths come from the run layout, with the config able to point elsewhere.
    # Reading an artifact produced by an earlier step is just asking the layout
    # for it - no filename bookkeeping between steps.
    in_path = layout.pick(trace.pipeline_path, layout.token_annotations)

    example = build_example(in_path, trace.user_prompt_index, trace.answerable, model_key)
    out_path = layout.pick(
        trace.output_dir,
        layout.attribution_example_dir(example.user_prompt_index, example.answerable),
    )
    out_path.mkdir(parents=True, exist_ok=True)

    # Print the resolved values, not just the key names: a section that the
    # config named wrong merges silently, and the first symptom is an OOM.
    print(
        f"run:    batch_size={trace.batch_size} "
        f"max_feature_nodes={trace.max_feature_nodes} offload={trace.offload} "
        f"contrastive={trace.contrastive}"
    )


    # A step that writes artifacts records the config that produced them.
    layout.snapshot_config()

    trace_prompt = example.prompt + example.generated_text[: example.target_token_start]

    model = gen_model(
        model_cfg.name, model_cfg.transcoder_set, model_cfg.dtype, model_cfg.backend
    )

    if example.hallucinated and trace.contrastive:
        target, probs, golden_token_id = build_custom_diff_target(
            model, trace_prompt, trace.golden_word, model_cfg.backend, example.target_token_id
        )

        trace_target = [target]
        contras_info = {
            "golden_word": trace.golden_word,
            "golden_token_id": golden_token_id,
            **probs
        }
        print(f"contrastive: {contras_info}")

    else:
        trace_target= torch.tensor(
            [example.target_token_id],
            dtype=torch.long
        )

    print("Running circuit attribution...")
    graph = attribute(
        prompt=trace_prompt,
        model=model,
        attribution_targets=trace_target,
        batch_size=trace.batch_size,
        max_feature_nodes=trace.max_feature_nodes,
        offload=None if trace.offload == "none" else trace.offload,
        verbose=True,
        )

    graph.to("cpu")
    for name in ("input_tokens", "selected_features", "activation_values"):
        value = getattr(graph, name)
        if hasattr(value, "cpu"):
            setattr(graph, name, value.cpu())

    graph_path = out_path / "graph.pt"
    graph.to_pt(str(graph_path))

    del model
    gc.collect()
    cleanup_cuda()

    print("Pruning and writing graph files...")
    create_graph_files(
        graph,
        slug=example.example_id,
        output_path=str(out_path),
        node_threshold=float(trace.node_threshold),
        edge_threshold=float(trace.edge_threshold),
    )

    features, scores = get_top_features(graph, 10)
    for (layer, position, feature_index), score in zip(features, scores):
        print(f"  L{layer} pos{position} feat{feature_index}: {score:.4f}")

    print(f"Saved graph:       {graph_path}")
    print(f"Saved graph files: {out_path / f'{example.example_id}.json'}")


def main() -> None:
    run(config_from_cli())


if __name__ == "__main__":
    main()
