"""Template for a pipeline step. Copy it when adding one.

The shape every step has:

    python Scripts/<step>.py
    python Scripts/<step>.py --config configs/palma.yaml

No flags beyond --config. Settings come from the config, paths from the run
layout, and the key inside responses{} from config.model_key.

Run this file as-is to see what the config resolves to:

    python Scripts/_template_step.py
"""

from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl, write_jsonl
from Scripts.common.paths import RunLayout, resolve_paths


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)

    # One call resolves every configured override against the layout default.
    # Reading an artifact an earlier step produced is just naming its layout
    # property - no filename bookkeeping between steps.
    paths = resolve_paths(
        layout, cfg.annotate_tokens,
        pipeline_path=layout.generated,
        output_path=layout.token_annotations,
    )
    model_key = config_model_key(cfg)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"model:  {cfg.model.name} ({cfg.model.dtype}) key={model_key}")
    print(f"in:     {paths.pipeline_path}")
    print(f"out:    {paths.output_path}")

    if not paths.pipeline_path.exists():
        print("\n(nothing to read yet - this is a template)")
        return

    # A step that writes artifacts records the config that produced them.
    layout.snapshot_config()

    records = read_jsonl(paths.pipeline_path)
    print(f"loaded {len(records)} records")

    # ... the actual work ...

    write_jsonl(paths.output_path, records)


def main() -> None:
    run(config_from_cli(__doc__))


if __name__ == "__main__":
    main()
