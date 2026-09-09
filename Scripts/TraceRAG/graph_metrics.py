"""Read the attribution graphs back and report how much of each is carried by error nodes.

Per graph: circuit-tracer's replacement and completeness scores, the share of the attribution
on feature, error and token nodes (one hop from the target logit and after propagation), and
how many of the active features `max_feature_nodes` kept. The shares are conditional on that
cap: every error node is kept, only the top features are. Everything is read from graph.pt.

    python Scripts/TraceRAG/graph_metrics.py --config configs/<x>.yaml
"""

from __future__ import annotations

from pathlib import Path

import torch
from circuit_tracer.graph import Graph, compute_graph_scores, compute_node_influence

from Scripts.common.config import Config
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths


class Blocks:
    """Where each kind of node lives in the adjacency matrix.

    circuit_tracer stores nodes as [features, errors, tokens, logits], with
    `n_pos * n_layers` error nodes and one token node per input token.
    """

    def __init__(self, graph: Graph) -> None:
        self.n_features = len(graph.selected_features)
        self.n_pos = graph.n_pos
        self.n_layers = graph.cfg.n_layers
        self.n_tokens = len(graph.input_tokens)
        self.n_logits = len(graph.logit_targets)
        self.error_start = self.n_features
        self.error_end = self.error_start + self.n_pos * self.n_layers
        self.token_end = self.error_end + self.n_tokens
        self.total = self.token_end + self.n_logits


def logit_weights(graph: Graph, blocks: Blocks) -> torch.Tensor:
    weights = torch.zeros(graph.adjacency_matrix.shape[0])
    weights[-blocks.n_logits:] = graph.logit_probabilities
    return weights


def error_share(graph: Graph, blocks: Blocks) -> dict:
    """Node-kind shares, both propagated and read off the target logit's own row."""
    replacement, completeness = compute_graph_scores(graph)

    influence = compute_node_influence(graph.adjacency_matrix, logit_weights(graph, blocks))
    totals = {
        "feature": float(influence[: blocks.n_features].sum()),
        "error": float(influence[blocks.error_start: blocks.error_end].sum()),
        "token": float(influence[blocks.error_end: blocks.token_end].sum()),
    }
    total = sum(totals.values()) or 1.0

    # The target logit is logit_targets[0] - circuit_tracing passes exactly one
    # attribution target, so the last row is it.
    row = graph.adjacency_matrix[-blocks.n_logits].abs()
    direct = {
        "feature": float(row[: blocks.n_features].sum()),
        "error": float(row[blocks.error_start: blocks.error_end].sum()),
        "token": float(row[blocks.error_end: blocks.token_end].sum()),
    }
    direct_total = sum(direct.values()) or 1.0

    return {
        "replacement_score": replacement,
        "completeness_score": completeness,
        **{f"total_{kind}_share": value / total for kind, value in totals.items()},
        **{f"direct_{kind}_share": value / direct_total for kind, value in direct.items()},
        "direct_attribution_l1": direct_total,
    }


def analyse(path: Path, prompt: dict) -> dict:
    """One graph's row."""
    graph = Graph.from_pt(str(path))
    graph.to("cpu")
    blocks = Blocks(graph)

    # How much of the feature side survived `max_feature_nodes`: every error node
    # is kept, only the top features are, and the rest are dropped as columns
    # before the rows are renormalised.
    n_active = int(graph.active_features.shape[0])
    n_selected = int(graph.selected_features.shape[0])

    return {
        "graph": prompt.get("graph_id", path.parent.name),
        "user_prompt_index": prompt.get("user_prompt_index"),
        "answerable": prompt.get("answerable"),
        "label": prompt.get("label"),
        "stratum": prompt.get("stratum"),
        "target_token_index": prompt.get("target_token_index"),
        "target_token_offset": prompt.get("target_token_offset"),
        "n_pos": blocks.n_pos,
        "n_layers": blocks.n_layers,
        "n_feature_nodes": blocks.n_features,
        "n_error_nodes": blocks.error_end - blocks.error_start,
        "n_active_features": n_active,
        "n_selected_features": n_selected,
        "feature_coverage": n_selected / n_active if n_active else None,
        "feature_cap_binds": n_selected < n_active,
        "attribution_shares": error_share(graph, blocks),
    }


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.matched_selection,
        output_path=layout.graph_metrics,
        graph_root=layout.matched_graphs,
    )
    print(f"run:    {cfg.run_name}")
    print(f"in:     {paths.pipeline_path}")
    print(f"graphs: {paths.graph_root}")
    print(f"out:    {paths.output_path}")

    prompts = list(iter_jsonl(paths.pipeline_path))
    print(f"graphs listed: {len(prompts)}")

    layout.snapshot_config()

    results = []
    for prompt in prompts:
        suffix = "answerable" if prompt["answerable"] else "unanswerable"
        graph_id = f"{prompt['user_prompt_index']}-{suffix}"
        graph_path = paths.graph_root / graph_id / "graph.pt"
        if not graph_path.exists():
            print(f"graph.pt missing for {graph_id}, skipped")
            continue
        prompt["graph_id"] = graph_id
        row = analyse(graph_path, prompt)
        results.append(row)

        shares = row["attribution_shares"]
        print(f"{graph_id} ({prompt['label']}/{prompt['stratum']}): "
              f"replacement={shares['replacement_score']:.3f} "
              f"completeness={shares['completeness_score']:.3f} "
              f"error direct={shares['direct_error_share']:.3f} "
              f"total={shares['total_error_share']:.3f} "
              f"features kept {row['n_selected_features']}/{row['n_active_features']}")

    if not results:
        raise SystemExit(f"no graph.pt found under {paths.graph_root}")

    write_jsonl(paths.output_path, results)
    print(f"wrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
