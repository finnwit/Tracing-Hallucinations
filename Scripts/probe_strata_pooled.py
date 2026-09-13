"""PR-AUC* of the pooled-trained probes, separately for answerable and unanswerable prompts.

    python Scripts/probe_strata_pooled.py --config configs/probe-strata-pooled.yaml

The dense and sparse probes trained on the pooled data are reloaded from their checkpoints and
scored on the test split. PR-AUC restated at one prevalence is printed per stratum as mean and
sample SD over the seeds.
"""

from __future__ import annotations

import statistics as st
from pathlib import Path

import numpy as np
import torch

from Scripts.baseline.hallurag_clf import HallucinationClassifier
from Scripts.common.config import Config, expand_env
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import iter_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.TraceRAG.sparse_clf import SentenceCache, screen
from Scripts.TraceRAG.trace_tree import average_precision_at_prevalence as ap_at
from Scripts.verifier import taxonomy_ragognizer as taxonomy

STATES = ["activations_layer_50_last_token", "activations_layer_100_last_token",
          "layer_50_last_token", "layer_100_last_token"]

LABEL = {
    "dense-single|layer_100_last_token": "CEV 100%",
    "dense-single|activations_layer_100_last_token": "IAV 100%",
    "dense-single|activations_layer_50_last_token": "IAV 50%",
    "dense-single|layer_50_last_token": "CEV 50%",
    "dense-combination|activations_layer_50_last_token&activations_layer_100_last_token": "IAV 50% + IAV 100%",
    "dense-combination|layer_50_last_token&layer_100_last_token": "CEV 50% + CEV 100%",
    "dense-combination|layer_100_last_token&activations_layer_50_last_token": "CEV 100% + IAV 50%",
    "dense-combination|activations_layer_50_last_token&layer_50_last_token&activations_layer_100_last_token&layer_100_last_token": "all four",
    "dense-combination|layer_50_last_token&activations_layer_100_last_token": "CEV 50% + IAV 100%",
    "dense-combination|layer_100_last_token&activations_layer_100_last_token": "CEV 100% + IAV 100%",
    "dense-combination|layer_50_last_token&activations_layer_50_last_token": "CEV 50% + IAV 50%",
    "sparse-topk1024|screened": "top-1024 by |z|",
    "sparse-presence-gate|screened": "presence gate",
    "sparse-no-selection|screened": "no selection",
}
ORDER = ["CEV 100%", "IAV 100%", "IAV 50%", "CEV 50%",
         "IAV 50% + IAV 100%", "CEV 50% + CEV 100%", "CEV 100% + IAV 50%", "all four",
         "CEV 50% + IAV 100%", "CEV 100% + IAV 100%", "CEV 50% + IAV 50%",
         "top-1024 by |z|", "presence gate", "no selection"]


def load_dense(path, model_key: str):
    """The four internal states, target and answerable flag of every scored test sentence."""
    blocks = {n: [] for n in STATES}
    target, answerable = [], []
    for rec in iter_jsonl(path):
        if rec.get("split") != "test":
            continue
        for sd in rec["responses"][model_key]["sentence_data"]:
            if sd["target"] is None:
                continue
            for name in STATES:
                blocks[name].append(np.asarray(sd["internal_states"][name], dtype=np.float32))
            target.append(bool(sd["target"]))
            answerable.append(bool(rec["answerable"]))
    return ({name: np.stack(blocks[name]) for name in STATES},
            np.asarray(target), np.asarray(answerable))


def score_dense(run: dict, cols: dict) -> list:
    sets = run["feature_sets"]
    index_of = {fs: i for i, fs in enumerate(sets)}
    ckpt_dir = expand_env(run["checkpoint_path"])
    out = []
    for rec in iter_jsonl(Path(expand_env(run["results_path"]))):
        if rec.get("classifier") != "hallurag":
            continue
        fs = rec["feature_set"]
        if fs not in index_of or rec["shuffled_labels"] or rec.get("cat_left_out"):
            continue
        seed = rec["seed"]
        X = np.concatenate([cols[n] for n in fs.split("&")], axis=1).astype(np.float32)
        net = HallucinationClassifier(X.shape[1])
        ck = torch.load(f"{ckpt_dir}/features-{index_of[fs]}-normal-seed-{seed}.pt",
                        map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model_state_dict"]); net.eval()
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(net(torch.tensor(X[i:i+1024]))).squeeze(1).numpy()
                                for i in range(0, len(X), 1024)])
        out.append((run["family"], fs, seed, p.astype(np.float32)))
        print("  dense", run["family"], fs, seed, flush=True)
    return out


def score_sparse(run: dict, scache: SentenceCache, smask: np.ndarray) -> list:
    slabels = np.asarray(scache.target)
    ssplit = np.asarray(scache.split)
    ckpt_dir = expand_env(run["checkpoint_path"])
    top_k, min_presence = run["top_k"], run["min_presence"]
    out, seen = [], set()
    selected, _, _ = screen(scache, ssplit == "train", slabels, int(top_k), int(min_presence))
    rows = np.flatnonzero(smask)
    lookup = np.full(scache.width, -1, dtype=np.int64)
    lookup[selected] = np.arange(len(selected))
    for rec in iter_jsonl(Path(expand_env(run["results_path"]))):
        if rec.get("classifier") != "sparse" or rec["shuffled_labels"] or rec.get("cat_left_out"):
            continue
        seed = rec["seed"]
        if seed in seen:
            continue        # the results file holds several append passes of the same seeds
        seen.add(seed)
        net = HallucinationClassifier(len(selected))
        ck = torch.load(f"{ckpt_dir}/sparse-0-normal-seed-{seed}.pt", map_location="cpu",
                        weights_only=False)
        net.load_state_dict(ck["model_state_dict"]); net.eval()
        parts = []
        with torch.no_grad():
            for s in range(0, len(rows), 512):
                blk = rows[s:s+512]
                X = np.zeros((len(blk), len(selected)), dtype=np.float32)
                for i, r in enumerate(blk):
                    a, b = scache.offsets[r], scache.offsets[r+1]
                    col = lookup[scache.indices[a:b].astype(np.int64)]
                    hit = col >= 0
                    X[i, col[hit]] = scache.values[a:b][hit]
                parts.append(torch.sigmoid(net(torch.tensor(X))).squeeze(1).numpy())
        p = np.concatenate(parts)
        out.append((run["family"], "screened", seed, p.astype(np.float32)))
        print("  sparse", run["family"], seed, flush=True)
    print("done", run["family"], "n_seeds", len(seen), flush=True)
    return out


def ms(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
        cache_path=layout.sparse_clf_cache,
    )
    print(f"run:   {cfg.run_name}")
    print(f"in:    {paths.pipeline_path}")
    print(f"cache: {paths.cache_path}")

    prevalence = float(step.prevalence)
    cols, target, answerable = load_dense(paths.pipeline_path, config_model_key(cfg))
    y = target.astype(np.int8)
    ans = answerable.astype(bool)
    print("dense join: test n=%d  answerable=%d  unanswerable=%d"
          % (len(y), ans.sum(), (~ans).sum()), flush=True)

    scache = SentenceCache.from_dict(
        torch.load(paths.cache_path, map_location="cpu", weights_only=False))
    ssplit = np.asarray(scache.split)
    smask = ssplit == "test"
    ys = np.asarray(scache.target)[smask].astype(np.int8)
    ansS = np.asarray([bool(t.get("answerable")) for t in scache.traits])[smask]
    assert len(ys) == len(y) and bool((ys == y).all()) and bool((ansS == ans).all()), \
        "sparse/dense row disagreement"

    scored = []
    for r in step.runs:
        if "feature_sets" in r:
            scored += score_dense(r, cols)
        else:
            scored += score_sparse(r, scache, smask)

    y = y.astype(int)
    rows = {}
    for family, fs, seed, p in scored:
        name = LABEL[f"{family}|{fs}"]
        s = p.astype(np.float64)
        e = {}
        for tag, msk in (("ans", ans), ("un", ~ans)):
            yy, ss = y[msk], s[msk]
            e[f"star_{tag}_step"] = ap_at(yy, ss, prevalence)
        rows.setdefault(name, []).append(e)

    print(f"\nPR-AUC* at p* = {prevalence:.4f}  (mean ± sample SD over seeds)")
    print(f"{'probe':22s} {'answerable':>13s} {'unanswerable':>13s}")
    for name in ORDER:
        d = rows[name]
        assert len(d) == 10, (name, len(d))
        a, u = (ms([e[f"star_{tag}_step"] for e in d]) for tag in ("ans", "un"))
        print(f"{name:22s} {a[0]:.3f}±{a[1]:.3f} {u[0]:.3f}±{u[1]:.3f}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
