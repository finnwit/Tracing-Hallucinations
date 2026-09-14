"""Edges of the features of interest among the top aggregated edges of each attribution graph.

Per graph the feature x feature edges of the pruned graph are summed over positions per
(source feature, target feature) pair, restricted to positions after the first '####' passage
heading, and the `top_k` pairs by summed |weight| are kept. Per feature of interest: the graphs
in which it ends an edge, its distinct edges, and its incoming and outgoing partners with the
number of graphs the edge occurs in and the partner's own graph count over all top-k sets.

    python Scripts/TraceRAG/foi_edges.py --config configs/<x>.yaml
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import torch
from circuit_tracer.graph import Graph, compute_edge_influence, prune_graph

from Scripts.common.config import Config
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths

# layer * KEY_STRIDE + feature; pair code = source key * PAIR_STRIDE + target key
KEY_STRIDE = 200_000
PAIR_STRIDE = 1 << 24


def content_start(graph_dir: Path) -> int:
    """Index of the first prompt token containing '####' (the first retrieved passage)."""
    payload = json.loads((graph_dir / "graph-metadata.json").read_text(encoding="utf-8"))
    tokens = payload["graphs"][0]["prompt_tokens"]
    start = next((i for i, t in enumerate(tokens) if "####" in t), None)
    if start is None:
        raise SystemExit(f"{graph_dir}: no '####' passage heading found")
    return int(start)


def extract(graph_path: Path, node_threshold: float, edge_threshold: float) -> dict:
    """Feature->feature edges of one pruned graph, as flat numpy arrays."""
    graph = Graph.from_pt(str(graph_path))
    graph.to("cpu")

    n_features = len(graph.selected_features)
    n_logits = len(graph.logit_targets)

    node_mask, edge_mask, _ = prune_graph(
        graph, node_threshold=node_threshold, edge_threshold=edge_threshold
    )

    logit_weights = torch.zeros(graph.adjacency_matrix.shape[0])
    logit_weights[-n_logits:] = graph.logit_probabilities
    pruned = graph.adjacency_matrix.clone()
    pruned[~node_mask] = 0
    pruned[:, ~node_mask] = 0
    scores = compute_edge_influence(pruned, logit_weights)
    del pruned

    # feature x feature block only; edge_mask[t, s] is "edge s -> t survives"
    block = (scores[:n_features, :n_features] * edge_mask[:n_features, :n_features]).abs()
    del scores
    dst, src = block.nonzero(as_tuple=True)
    weight = block[dst, src].numpy().astype(np.float64)
    del block

    meta = graph.active_features[graph.selected_features].numpy()  # (n_features, 3)
    layer, position, feature = meta[:, 0], meta[:, 1], meta[:, 2]
    key = layer.astype(np.int64) * KEY_STRIDE + feature.astype(np.int64)

    src = src.numpy()
    dst = dst.numpy()
    out = {
        "n_edges": int(src.shape[0]),
        "src_key": key[src], "dst_key": key[dst],
        "src_pos": position[src].astype(np.int32), "dst_pos": position[dst].astype(np.int32),
        "weight": weight,
    }
    del graph
    return out


def aggregate(edges: dict, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pair code, summed weight) for the edges selected by `keep`, sorted by code."""
    code = edges["src_key"][keep] * PAIR_STRIDE + edges["dst_key"][keep]
    w = edges["weight"][keep]
    order = np.argsort(code, kind="stable")
    code = code[order]
    w = w[order]
    uniq, start = np.unique(code, return_index=True)
    summed = np.add.reduceat(w, start) if uniq.size else np.zeros(0)
    return uniq, summed


def position_mask(edges: dict, start: int) -> np.ndarray:
    return (edges["src_pos"] >= start) & (edges["dst_pos"] >= start)


def topk_codes(code: np.ndarray, weight: np.ndarray, k: int) -> np.ndarray:
    if code.size <= k:
        return np.sort(code)
    idx = np.argpartition(-weight, k)[:k]
    return np.sort(code[idx])


def name_of(key: int) -> str:
    return f"L{key // KEY_STRIDE}/{key % KEY_STRIDE}"


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.features_of_interest,
        selection_path=layout.matched_selection,
        graph_root=layout.matched_graphs,
        output_path=layout.foi_edges,
    )
    print(f"run:       {cfg.run_name}")
    print(f"in:        {paths.pipeline_path}")
    print(f"selection: {paths.selection_path}")
    print(f"graphs:    {paths.graph_root}")
    print(f"out:       {paths.output_path}")

    feats = [r["feature"] for r in json.loads(paths.pipeline_path.read_text())]
    key_of = {}
    for f in feats:
        layer, idx = (int(x) for x in f[1:].split("/"))
        key_of[layer * KEY_STRIDE + idx] = f
    rows = read_jsonl(paths.selection_path)
    names = sorted(f"{x['user_prompt_index']}-{x['stratum']}" for x in rows)
    print(f"graphs: {len(names)}, features: {len(feats)}, top_k: {step.top_k}")

    layout.snapshot_config()

    topk = {}
    for i, name in enumerate(names, 1):
        gdir = paths.graph_root / name
        start = content_start(gdir)
        edges = extract(gdir / "graph.pt", step.node_threshold, step.edge_threshold)
        code, weight = aggregate(edges, position_mask(edges, start))
        topk[name] = topk_codes(code, weight, step.top_k)
        del edges
        print(f"[{i}/{len(names)}] {name}: {topk[name].size} edges")

    graphs_of = collections.defaultdict(set)   # key -> graphs in which it ends a top-k edge
    edges_of = collections.defaultdict(set)    # feature of interest -> distinct edge codes
    incoming = collections.defaultdict(lambda: collections.defaultdict(set))
    outgoing = collections.defaultdict(lambda: collections.defaultdict(set))
    for name in names:
        for c in topk[name].tolist():
            s, d = divmod(c, PAIR_STRIDE)
            graphs_of[s].add(name)
            graphs_of[d].add(name)
            if s in key_of:
                edges_of[s].add(c)
                outgoing[s][d].add(name)
            if d in key_of:
                edges_of[d].add(c)
                incoming[d][s].add(name)

    def partners(table):
        rows = sorted(table.items(), key=lambda x: (-len(x[1]), x[0]))
        return {name_of(k): {"edge_graphs": len(v), "partner_graphs": len(graphs_of[k])}
                for k, v in rows}

    result = {}
    print(f"\n{'feature':14s} {'graphs':>6s} {'edges':>6s} {'in':>4s} {'out':>4s}")
    for key, f in key_of.items():
        result[f] = {
            "n_graphs": len(graphs_of[key]),
            "n_distinct_edges": len(edges_of[key]),
            "incoming": partners(incoming[key]),
            "outgoing": partners(outgoing[key]),
        }
        r = result[f]
        print(f"{f:14s} {r['n_graphs']:>6d} {r['n_distinct_edges']:>6d} "
              f"{len(r['incoming']):>4d} {len(r['outgoing']):>4d}")

    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
