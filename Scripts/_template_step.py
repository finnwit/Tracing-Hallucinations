"""Template for a pipeline step. Copy it when porting a script off argparse.

The shape every step should have:

    python Scripts/<step>.py

No flags. Settings come from the default project config.

Run this file as-is to see what the config resolves to:

    python Scripts/_template_step.py
"""

from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import read_jsonl, write_jsonl
from Scripts.common.paths import RunLayout


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)

    # Paths come from the run layout, with the config able to point elsewhere.
    # Reading an artifact produced by an earlier step is just asking the layout
    # for it - no filename bookkeeping between steps.
    in_path = layout.pick(cfg.annotate_tokens.pipeline_path, layout.generated)
    out_path = layout.pick(cfg.annotate_tokens.output_path, layout.token_annotations)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"model:  {cfg.model.name} ({cfg.model.dtype})")
    print(f"in:     {in_path}")
    print(f"out:    {out_path}")

    if not in_path.exists():
        print("\n(nothing to read yet - this is a template)")
        return

    # A step that writes artifacts records the config that produced them.
    layout.snapshot_config()

    records = read_jsonl(in_path)
    model_key = cfg.model_key
    print(f"loaded {len(records)} records, model_key={model_key}")

    # ... the actual work ...

    write_jsonl(out_path, records)


def main() -> None:
    run(config_from_cli(__doc__))


if __name__ == "__main__":
    main()
