from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.paths import RunLayout
from Scripts.common.io import append_jsonl, existing_keys, iter_jsonl, record_key
from Scripts.common.utils import line_len

from collections.abc import Iterator
from functools import partial
from pathlib import Path

import torch
from tqdm import tqdm
from circuit_tracer import ReplacementModel
from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
import huggingface_hub
from transformer_lens import loading_from_pretrained as tl_loading

DECODER_CHUNK_SIZE = 16_384


def gen_model(model_name: str, transcoder_name: str, dtype: str, backend: str):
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


def example_id(record: dict) -> str:
    suffix = "answerable" if record["answerable"] else "unanswerable"
    return f"{record['user_prompt_index']}-{suffix}"


def validate_resume(out_path: Path, model_key: str) -> None:
    """Do not silently skip records produced before error vectors were added."""
    for record in iter_jsonl(out_path):
        response = record["responses"][model_key]
        relative_path = response.get("transcoder_error_vectors")
        if relative_path is None or not (out_path.parent / relative_path).is_file():
            raise RuntimeError(
                f"{out_path} contains feature-only records; choose a new "
                "forward.out_path to recompute them with error vectors"
            )


def reconstruct_sparse(
    transcoder: SingleLayerTranscoder,
    features: torch.Tensor,
    inputs: torch.Tensor,
) -> torch.Tensor:
    """Decode active features without constructing all attribution vectors."""
    positions, feature_ids = features.indices()
    values = features.values()
    reconstruction = torch.zeros(
        features.shape[0],
        transcoder.d_model,
        dtype=features.dtype,
        device=features.device,
    )

    for start in range(0, features._nnz(), DECODER_CHUNK_SIZE):
        stop = min(start + DECODER_CHUNK_SIZE, features._nnz())
        decoders = transcoder._get_decoder_vectors(feature_ids[start:stop])
        decoders.mul_(values[start:stop, None])
        reconstruction.index_add_(0, positions[start:stop], decoders)
        del decoders

    if transcoder.W_skip is not None:
        reconstruction.add_(transcoder.compute_skip(inputs))
    return reconstruction.add_(transcoder.b_dec)


def get_activations_and_errors(
    model: ReplacementModel,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect sparse features and dense errors during one model forward."""
    if not isinstance(model.transcoders, TranscoderSet):
        raise TypeError("forward error collection requires a per-layer TranscoderSet")

    n_layers = len(model.transcoders)
    feature_layers: list[torch.Tensor | None] = [None] * n_layers
    error_layers: list[torch.Tensor | None] = [None] * n_layers
    pending: dict[int, torch.Tensor] = {}
    hooks = []

    def collect_features(acts, _hook, layer: int):
        inputs = acts.squeeze(0)
        dense = model.transcoders[layer].encode(inputs)
        dense[model.zero_positions] = 0
        sparse = dense.to_sparse().coalesce()
        del dense

        pending[layer] = reconstruct_sparse(model.transcoders[layer], sparse, inputs)
        feature_layers[layer] = sparse.detach().cpu()
        return acts

    def collect_errors(acts, _hook, layer: int):
        errors = acts.squeeze(0) - pending.pop(layer)
        errors[model.zero_positions] = 0
        error_layers[layer] = errors.detach().cpu()
        return acts

    for layer in range(n_layers):
        hooks.extend(
            [
                (
                    f"blocks.{layer}.{model.feature_input_hook}",
                    partial(collect_features, layer=layer),
                ),
                (
                    f"blocks.{layer}.{model.feature_output_hook}",
                    partial(collect_errors, layer=layer),
                ),
            ]
        )

    with torch.inference_mode():
        model.run_with_hooks(input_ids, fwd_hooks=hooks, return_type=None)

    if pending or any(item is None for item in feature_layers + error_layers):
        raise RuntimeError("not all transcoder hooks ran")

    features = torch.stack(feature_layers).coalesce()  # type: ignore[arg-type]
    errors = torch.stack(error_layers)  # type: ignore[arg-type]
    return features, errors


def annotated(
    model: ReplacementModel,
    records: Iterator[dict],
    model_key: str,
    features_dir: Path,
    out_path: Path,
    total: int | None = None,
    done: set | None = None,
) -> Iterator[dict]:
    done = done or set()

    features_dir.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(total=total, initial=len(done), desc="Forward", unit="record")

    try:
        for record in records:
            if record_key(record) in done:
                continue

            response = record["responses"][model_key]
            if response is None:
                pbar.update()
                continue

            input_ids = model.ensure_tokenized(
                response["prompt"] + response["generated_text"]
            )

            feature_path = features_dir / f"{example_id(record)}.pt"
            error_path = feature_path.with_name(f"{feature_path.stem}-errors.pt")

            try:
                activations, error_vectors = get_activations_and_errors(model, input_ids)
            except Exception as error:
                raise RuntimeError(
                    f"forward hooks failed for example {example_id(record)}"
                ) from error

            torch.save(activations, feature_path)
            torch.save(error_vectors, error_path)

            response["transcoder_features"] = str(
                feature_path.relative_to(out_path.parent)
            )
            response["transcoder_error_vectors"] = str(
                error_path.relative_to(out_path.parent)
            )
            response["transcoder_features_tokens"] = int(input_ids.shape[-1])

            del activations, error_vectors

            pbar.update()
            pbar.set_postfix(tokens=response["transcoder_features_tokens"])

            yield record
    finally:
        pbar.close()


def main() -> None:
    cfg: Config = config_from_cli()
    forward = cfg.forward

    layout = RunLayout(cfg)

    in_path = layout.pick(forward.pipeline_path, layout.token_annotations)
    out_path = layout.pick(forward.out_path, layout.transcoder_features)
    features_dir = layout.pick(forward.features_dir, layout.transcoder_features_dir)

    model_cfg = cfg.model
    model_key = cfg.model_key or model_cfg.name.split("/")[-1]
    records = iter_jsonl(in_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(out_path)
    if done:
        validate_resume(out_path, model_key)
        print(f"resuming: {len(done)} records already in {out_path}", flush=True)

    model = gen_model(
        model_cfg.name, model_cfg.transcoder_set, model_cfg.dtype, model_cfg.backend
    )

    layout.snapshot_config()

    with out_path.open("a", encoding="utf-8") as handle:
        for record in annotated(
            model, records, model_key, features_dir, out_path, line_len(in_path), done
        ):
            append_jsonl(out_path, record, handle)


if __name__ == "__main__":
    main()
