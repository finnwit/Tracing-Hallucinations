"""Presence of the features of interest in each attribution graph.

A feature is present in a graph when its most influential selected node lies within the first
`node_threshold` of the graph's cumulative normalised influence (all node types, descending).
A feature without a selected node gets a null score and counts as absent.

    python Scripts/TraceRAG/foi_presence.py --config configs/<x>.yaml
"""

from __future__ import annotations

import json
import time

import torch
from circuit_tracer.graph import Graph, compute_node_influence

from Scripts.common.config import Config
from Scripts.common.io import write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths


def logit_weights(g):
    w = torch.zeros(g.adjacency_matrix.shape[0])
    w[-len(g.logit_targets):] = g.logit_probabilities
    return w


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.features_of_interest,
        output_path=layout.foi_presence,
        graph_root=layout.matched_graphs,
    )
    print(f"run:    {cfg.run_name}")
    print(f"in:     {paths.pipeline_path}")
    print(f"graphs: {paths.graph_root}")
    print(f"out:    {paths.output_path}")

    feats = [r["feature"] for r in json.loads(paths.pipeline_path.read_text())]
    seeds = [tuple(int(x) for x in f[1:].split("/")) for f in feats]

    dirs = sorted(d for d in paths.graph_root.iterdir() if (d / "graph.pt").exists())
    print(f"graphs: {len(dirs)}, features: {len(seeds)}")

    layout.snapshot_config()

    rows = []
    for i, d in enumerate(dirs, 1):
        t0 = time.time()
        g = Graph.from_pt(str(d / "graph.pt")); g.to("cpu")
        active = g.active_features.tolist()
        selected = g.selected_features.tolist()
        node_of = {}
        for ni, ai in enumerate(selected):
            l, _p, f = active[ai]
            node_of.setdefault((int(l), int(f)), []).append(ni)
        infl = compute_node_influence(g.adjacency_matrix, logit_weights(g))
        ss, si = torch.sort(infl, descending=True)
        cum = torch.cumsum(ss, 0) / torch.sum(ss)
        cum_of = torch.zeros_like(infl); cum_of[si] = cum
        for (l, f) in seeds:
            nodes = node_of.get((l, f), [])
            row = {"graph": d.name, "feature": f"L{l}/{f}"}
            if not nodes:
                row["cumulative_score"] = None
                row["present"] = False
            else:
                best = max(nodes, key=lambda n: float(infl[n]))
                cs = float(cum_of[best])
                row["cumulative_score"] = cs
                row["present"] = bool(step.node_threshold >= cs)
            rows.append(row)
        print(f"[{i}/{len(dirs)}] {d.name} {time.time()-t0:.1f}s")

    write_jsonl(paths.output_path, rows)
    print(f"wrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
