"""Structural group statistics over the matched attribution graphs.

Each attribution share (replacement, completeness, feature/error/token, total and direct) is
compared between hallucinated and grounded graphs as a stratum-weighted difference. The verdict
label is permuted within the answerability stratum; every outcome gets its own raw permutation p.

    python Scripts/TraceRAG/graph_stats.py --config configs/<x>.yaml
"""

from __future__ import annotations

import collections
import json

import numpy as np

from Scripts.common.config import Config
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths

STRATA = ("answerable", "unanswerable")


def weighted_delta(present: np.ndarray, verdict: np.ndarray,
                   stratum: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Stratum-weighted hallucinated-minus-grounded difference, per column."""
    delta = np.zeros(present.shape[1], dtype=np.float64)
    for index, _ in enumerate(STRATA):
        in_stratum = stratum == index
        hallucinated = in_stratum & (verdict == 1)
        grounded = in_stratum & (verdict == 0)
        if not hallucinated.any() or not grounded.any():
            continue
        delta += weights[index] * (present[hallucinated].mean(axis=0)
                                   - present[grounded].mean(axis=0))
    return delta


def continuous_test(values: np.ndarray, verdict: np.ndarray, stratum: np.ndarray,
                    weights: np.ndarray, n_permutations: int,
                    rng: np.random.Generator) -> dict:
    """Within-stratum permutation test on one per-graph number."""
    column = values.reshape(-1, 1)
    observed = float(weighted_delta(column, verdict, stratum, weights)[0])
    stratum_indices = [np.flatnonzero(stratum == index) for index, _ in enumerate(STRATA)]
    shuffled = verdict.copy()
    null = np.empty(n_permutations, dtype=np.float64)
    for step in range(n_permutations):
        for indices in stratum_indices:
            shuffled[indices] = rng.permutation(verdict[indices])
        null[step] = float(weighted_delta(column, shuffled, stratum, weights)[0])
    p_value = (1.0 + (np.abs(null) >= abs(observed)).sum()) / (1.0 + n_permutations)
    return {
        "delta_stratum_weighted": observed,
        "p_permutation": float(p_value),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if n_permutations > 1 else None,
    }


def describe(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else None,
        "median": float(np.median(values)),
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.graph_metrics,
        output_path=layout.graph_stats,
    )
    print(f"run: {cfg.run_name}")
    print(f"in:  {paths.pipeline_path}")
    print(f"out: {paths.output_path}")

    graphs = read_jsonl(paths.pipeline_path)
    print(f"graphs: {len(graphs)}")

    cells = collections.Counter((g["label"], g["stratum"]) for g in graphs)
    print("cells: " + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in sorted(cells.items())))

    layout.snapshot_config()

    verdict = np.array([1 if g["label"] == "hallucinated" else 0 for g in graphs], dtype=np.int64)
    stratum = np.array([STRATA.index(g["stratum"]) for g in graphs], dtype=np.int64)
    weights = np.array([float((stratum == index).sum()) for index, _ in enumerate(STRATA)])
    weights = weights / weights.sum()

    share_keys = ["replacement_score", "completeness_score",
                  "total_feature_share", "total_error_share", "total_token_share",
                  "direct_feature_share", "direct_error_share", "direct_token_share"]
    shares = {}
    for key in share_keys:
        values = np.array([float(g["attribution_shares"][key]) for g in graphs])
        rng = np.random.default_rng(step.seed)
        shares[key] = {
            "by_cell": {f"{label}/{s}": describe(np.array(
                [float(g["attribution_shares"][key]) for g in graphs
                 if g["label"] == label and g["stratum"] == s]))
                for label in ("hallucinated", "grounded") for s in STRATA},
            "overall": describe(values),
            "verdict_test": continuous_test(values, verdict, stratum, weights,
                                            step.permutations, rng),
        }
        print(f"  {key:<22} delta={shares[key]['verdict_test']['delta_stratum_weighted']:+.4f} "
              f"p={shares[key]['verdict_test']['p_permutation']:.4f}")

    payload = {
        "n_graphs": len(graphs),
        "cells": {f"{k[0]}/{k[1]}": v for k, v in sorted(cells.items())},
        "permutations": step.permutations,
        "seed": step.seed,
        "n_continuous_outcomes_tested": len(share_keys),
        "attribution_shares": shares,
    }
    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nwrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
