from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.paths import RunLayout
from Scripts.common.io import append_jsonl, existing_keys, iter_jsonl, record_key
from Scripts.common.utils import line_len

from collections.abc import Iterator
from pathlib import Path

import torch
from tqdm import tqdm
from circuit_tracer import ReplacementModel
import huggingface_hub
from transformer_lens import loading_from_pretrained as tl_loading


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

            try:
                _, activations = model.get_activations(input_ids, sparse=True)
            except Exception as error:
                raise RuntimeError(
                    f"activations failed for example {example_id(record)}"
                ) from error

            feature_path = features_dir / f"{example_id(record)}.pt"
            torch.save(activations.detach().to("cpu"), feature_path)

            response["transcoder_features"] = str(
                feature_path.relative_to(out_path.parent)
            )
            response["transcoder_features_tokens"] = int(input_ids.shape[-1])

            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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

    model = gen_model(
        model_cfg.name, model_cfg.transcoder_set, model_cfg.dtype, model_cfg.backend
    )

    layout.snapshot_config()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(out_path)
    if done:
        print(f"resuming: {len(done)} records already in {out_path}", flush=True)

    with out_path.open("a", encoding="utf-8") as handle:
        for record in annotated(
            model, records, model_key, features_dir, out_path, line_len(in_path), done
        ):
            append_jsonl(out_path, record, handle)


if __name__ == "__main__":
    main()
