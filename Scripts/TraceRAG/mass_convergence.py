"""Cumulative feature influence per graph, read off at fixed feature-node cut points.

The feature nodes of each graph are ranked by influence on the logit nodes; the cumulative
fraction of the graph's own feature influence is reported at every cut point.

    python Scripts/TraceRAG/mass_convergence.py --config configs/mass-convergence.yaml
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from circuit_tracer.graph import Graph, compute_node_influence

from Scripts.common.config import Config
from Scripts.common.paths import RunLayout, load_step, resolve_paths

CUTS = (1024, 2048, 4096, 8192, 12288, 16384)


def convergence(path: Path, cuts=CUTS) -> dict:
    graph = Graph.from_pt(str(path))

    n_logits = len(graph.logit_targets)
    n_features = len(graph.selected_features)

    logit_weights = torch.zeros(graph.adjacency_matrix.shape[0])
    logit_weights[-n_logits:] = graph.logit_probabilities
    influence = compute_node_influence(graph.adjacency_matrix, logit_weights)

    # feature nodes only: the cap applies to them and to nothing else
    feat = influence[:n_features].sort(descending=True).values
    total = float(feat.sum())
    cum = torch.cumsum(feat, dim=0) / total

    row = {
        "graph": str(path),
        "n_feature_nodes": int(n_features),
        "n_active_features": int(graph.active_features.shape[0]),
        "total_feature_influence": total,
        "cumulative_at": {
            str(c): (float(cum[c - 1]) if c <= n_features else None) for c in cuts
        },
    }
    return row


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(layout, step, output_path=layout.mass_convergence)
    print(f"run: {cfg.run_name}")
    print(f"out: {paths.output_path}")

    layout.snapshot_config()

    rows = [convergence(layout.attribution_dir / folder / "graph.pt") for folder in step.graphs]

    width = max(len(folder) for folder in step.graphs)
    print(f"{'graph':{width}}  {'nodes':>6}  " + "  ".join(f"{c:>7}" for c in CUTS) + "  active")
    for folder, r in zip(step.graphs, rows):
        cells = []
        for c in CUTS:
            v = r["cumulative_at"][str(c)]
            cells.append(f"{v:7.4f}" if v is not None else f"{'-':>7}")
        print(f"{folder:{width}}  {r['n_feature_nodes']:6}  " + "  ".join(cells)
              + f"  {r['n_active_features']:6}")

    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps(rows, indent=2))
    print("\nwrote " + str(paths.output_path))


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
