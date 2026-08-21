"""Cache transcoder activations and error vectors from one forward pass.

Runs circuit-tracer's attribution setup over every annotated response and writes
the sparse activation matrix and the dense error vectors to a .pt pair per
example; the JSONL keeps the paths rather than the numbers.

    python Scripts/TraceRAG/forward.py
    python Scripts/TraceRAG/forward.py --config configs/palma.yaml
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import huggingface_hub
import torch
from circuit_tracer import ReplacementModel
from tqdm import tqdm
from transformer_lens import loading_from_pretrained as tl_loading

from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import append_jsonl, existing_keys, iter_jsonl, record_key
from Scripts.common.paths import load_step, resolve_paths
from Scripts.common.utils import line_len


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
    """Do not skip records that were written before error vectors were added."""
    for record in iter_jsonl(out_path):
        response = record["responses"][model_key]
        relative_path = response.get("transcoder_error_vectors")
        if relative_path is None or not (out_path.parent / relative_path).is_file():
            raise RuntimeError(
                f"{out_path} contains feature-only records; choose a new "
                "forward.out_path to recompute them with error vectors"
            )


def get_activations_and_errors(
    model: ReplacementModel,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use circuit-tracer's attribution setup to compute features and error nodes."""
    attribution = model.setup_attribution(input_ids)
    activations = attribution.activation_matrix.detach().to("cpu").coalesce()
    error_vectors = attribution.error_vectors.detach().to("cpu")
    del attribution
    return activations, error_vectors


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

            response = record["responses"].get(model_key)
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
                    f"attribution setup failed for example {example_id(record)}"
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            pbar.update()
            pbar.set_postfix(tokens=response["transcoder_features_tokens"])

            yield record
    finally:
        pbar.close()


def main() -> None:
    cfg, step, layout = load_step(__file__, __doc__)
    paths = resolve_paths(
        layout, step,
        # 03a, not 03: target_grounded passes every record through and adds
        # annotate_tokens.target_token to the grounded ones. trace_tree derives
        # its pre-cutoff window from that field, and a grounded response without
        # it has no defined cutoff, so reading 03 here drops the whole grounded
        # class from the tree.
        pipeline_path=layout.target_grounded,
        output_path=layout.transcoder_features,
        features_dir=layout.transcoder_features_dir,
    )
    in_path, out_path, features_dir = (
        paths.pipeline_path, paths.output_path, paths.features_dir
    )

    model_cfg = cfg.model
    model_key = config_model_key(cfg)
    records = iter_jsonl(in_path)

    model = gen_model(
        model_cfg.name, model_cfg.transcoder_set, model_cfg.dtype, model_cfg.backend
    )

    layout.snapshot_config()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(out_path)
    if done:
        validate_resume(out_path, model_key)
        print(f"resuming: {len(done)} records already in {out_path}", flush=True)

    with out_path.open("a", encoding="utf-8") as handle:
        for record in annotated(
            model, records, model_key, features_dir, out_path, line_len(in_path), done
        ):
            append_jsonl(out_path, record, handle)


if __name__ == "__main__":
    main()
