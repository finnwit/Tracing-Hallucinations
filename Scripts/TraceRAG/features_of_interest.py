"""Features of interest: features that recur across the selection-frequency tables of the tree arms.

Per feature the highest selection frequency and the best rank over all arms are kept; a feature
enters when both pass the thresholds.

    python Scripts/TraceRAG/features_of_interest.py --config configs/features-of-interest.yaml
"""

from __future__ import annotations

import json

from Scripts.common.config import Config
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(layout, step, output_path=layout.features_of_interest)
    print(f"run: {cfg.run_name}")
    print(f"out: {paths.output_path}")

    layout.snapshot_config()

    best: dict = {}
    for arm in step.arms:
        for r in read_jsonl(layout.root / arm / "selection-frequency.jsonl"):
            b = best.setdefault(
                f"L{r['layer']}/{r['feature']}", {"sf": 0.0, "rank": 10**9, "arms": []}
            )
            sf = float(r["selection_frequency"])
            b["sf"] = max(b["sf"], sf)
            b["rank"] = min(b["rank"], int(r["rank"]))
            if sf >= step.min_selection_frequency:
                b["arms"].append(arm)

    family = {
        f: v for f, v in best.items()
        if v["sf"] >= step.min_selection_frequency and v["rank"] <= step.max_rank
    }
    rows = [
        {"feature": f, "selection_frequency": v["sf"], "rank": v["rank"],
         "arms": sorted(set(v["arms"]))}
        for f, v in sorted(family.items(), key=lambda x: -x[1]["sf"])
    ]

    for r in rows:
        print(f"{r['feature']:14s} sf={r['selection_frequency']:.3f} rank={r['rank']:>3d}  "
              + ",".join(r["arms"]))
    print(f"\n{len(rows)} features")

    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps(rows, indent=2))
    print("wrote " + str(paths.output_path))


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
