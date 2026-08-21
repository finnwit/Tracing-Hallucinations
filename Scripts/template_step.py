"""Template for a pipeline step. Copy it when adding one.

Every step has the same shape:

    python Scripts/<step>.py
    python Scripts/<step>.py --config configs/palma.yaml

No flags beyond --config. load_step() reads the config, picks the section named
after this file, and builds the run layout; resolve_paths() turns the section's
pipeline_path / output_path into real paths; config.model_key() names the key
inside responses{}. Adding a step means adding a `<step>:` section with those two
keys - the name has to match the file, or load_step() will say so.

    python Scripts/template_step.py
"""

from __future__ import annotations

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl, write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    # One call resolves every configured override against its layout default.
    # Reading an artifact an earlier step produced is just naming its layout
    # property - no filename bookkeeping between steps.
    paths = resolve_paths(
        layout, step,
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
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
