"""Presence difference of each feature of interest between hallucinated and grounded graphs.

Per feature the hallucinated-minus-grounded difference in presence is averaged over the two
answerability strata. Verdict labels are shuffled within the stratum; the maximum |difference|
over all features is the null statistic (Westfall-Young), so p_adj is adjusted over the family.

    python Scripts/TraceRAG/foi_stats.py --config configs/<x>.yaml
"""

from __future__ import annotations

import collections
import json
import random

from Scripts.common.config import Config
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths

STRATA = ("answerable", "unanswerable")


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.foi_presence,
        selection_path=layout.matched_selection,
        output_path=layout.foi_stats,
    )
    print(f"run:       {cfg.run_name}")
    print(f"in:        {paths.pipeline_path}")
    print(f"selection: {paths.selection_path}")
    print(f"out:       {paths.output_path}")

    lab = {}
    for x in read_jsonl(paths.selection_path):
        lab[f"{x['user_prompt_index']}-{x['stratum']}"] = (x["label"], x["stratum"])
    graphs = sorted(lab)
    strata = {s: [g for g in graphs if lab[g][1] == s] for s in STRATA}

    presence = collections.defaultdict(dict)
    for r in read_jsonl(paths.pipeline_path):
        presence[r["feature"]][r["graph"]] = r["present"]
    feats = sorted(presence)
    P = {f: {g: bool(presence[f][g]) for g in graphs} for f in feats}
    print(f"graphs: {len(graphs)}, features: {len(feats)}")

    layout.snapshot_config()

    n = step.graphs_per_verdict

    def dl(f, v):
        return sum((sum(1 for g in gs if v[g] == "hallucinated" and P[f][g])
                    - sum(1 for g in gs if v[g] == "grounded" and P[f][g])) / n
                   for gs in strata.values()) / 2

    obs = {f: dl(f, {g: lab[g][0] for g in graphs}) for f in feats}
    rng = random.Random(step.seed)
    base = {s: [lab[g][0] for g in gs] for s, gs in strata.items()}
    mx = []
    for _ in range(step.permutations):
        v = {}
        for s, gs in strata.items():
            l2 = base[s][:]
            rng.shuffle(l2)
            for g, l in zip(gs, l2):
                v[g] = l
        mx.append(max(abs(dl(f, v)) for f in feats))
    mx.sort()
    N = len(mx)
    quantiles = {"q50": mx[N // 2], "q95": mx[int(.95 * N)], "q99": mx[int(.99 * N)]}
    print("permuted maxima: " + "  ".join(f"{k}={v:.4f}" for k, v in quantiles.items()))

    c = collections.Counter(round(m, 4) for m in mx)
    atoms = []
    cum = 0
    for val in sorted(c, reverse=True)[:8]:
        cum += c[val]
        atoms.append({"max": val, "count": c[val], "cumulative_share": cum / N})

    print(f"\n{'feature':14s} {'graphs':>6s} {'delta':>8s} {'p_adj':>7s}")
    rows = []
    for f in sorted(feats, key=lambda x: (-abs(obs[x]), x)):
        k = sum(P[f].values())
        p = sum(1 for m in mx if m >= abs(obs[f])) / N
        cnt = collections.Counter()
        for g in graphs:
            if P[f][g]:
                cnt[(lab[g][1], lab[g][0])] += 1
        print(f"{f:14s} {k:>6d} {obs[f]:>+8.4f} {p:>7.4f}")
        rows.append({
            "feature": f,
            "graphs": k,
            "delta": obs[f],
            "p_adj": p,
            "unanswerable_hallucinated": cnt[("unanswerable", "hallucinated")] / n,
            "unanswerable_grounded": cnt[("unanswerable", "grounded")] / n,
            "answerable_hallucinated": cnt[("answerable", "hallucinated")] / n,
            "answerable_grounded": cnt[("answerable", "grounded")] / n,
        })

    payload = {
        "permutations": step.permutations,
        "seed": step.seed,
        "quantiles": quantiles,
        "atoms": atoms,
        "features": rows,
    }
    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"\nwrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
