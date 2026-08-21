"""Attribute one hallucinated token with circuit-tracer.

Picks the example named by circuit_tracing.user_prompt_index / .answerable out
of the step-3 token annotations, cuts the generation just before the target
token, and writes the attribution graph plus its portable JSONL exports.

    python Scripts/circuit_tracing.py
    python Scripts/circuit_tracing.py --config configs/trace-213-answerable.yaml
"""

from __future__ import annotations

import gc

import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.utils import create_graph_files
from circuit_tracer.utils.demo_utils import (
    cleanup_cuda,
    get_top_features,
    get_unembed_vecs,
)

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.examples import build_example
from Scripts.common.paths import RunLayout, load_step, resolve_paths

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


def run(cfg: Config, trace: Config, layout: RunLayout) -> None:
    model_key = config_model_key(cfg)
    model_cfg = cfg.model

    # Paths come from the run layout, with the config able to point elsewhere.
    # Reading an artifact produced by an earlier step is just asking the layout
    # for it - no filename bookkeeping between steps.
    in_path = resolve_paths(
        layout, trace, pipeline_path=layout.token_annotations
    ).pipeline_path

    example = build_example(
        in_path,
        trace.user_prompt_index,
        trace.answerable,
        model_key,
        trace.target_token_offset,
    )
    # The default depends on the example, so this resolves after build_example.
    out_path = resolve_paths(
        layout, trace,
        output_path=layout.attribution_example_dir(
            example.user_prompt_index, example.answerable
        ),
    ).output_path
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

    trace_prompt = example.trace_prompt

    model = gen_model(
        model_cfg.name, model_cfg.transcoder_set, model_cfg.dtype, model_cfg.backend
    )
    tokenizer = model.tokenizer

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
        # A contrastive run answers a different question than the plain one, so
        # it gets its own folder instead of overwriting the example's graph.
        out_path = out_path.with_name(f"{out_path.name}-{trace.golden_word}-contr")
        out_path.mkdir(parents=True, exist_ok=True)

    elif trace.target:
        encoded = tokenizer.encode(trace.target, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"trace.target {trace.target!r} tokenizes to {len(encoded)} tokens; expected 1.")
        trace_target = torch.tensor([encoded[0]], dtype=torch.long)
        out_path = out_path.with_name(f"{out_path.name}-to-{trace.target}")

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
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
