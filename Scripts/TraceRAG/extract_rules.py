"""Re-fit the trees an arm reports and dump their decision rules.

The tree step keeps only which columns each run selected, not the trees, so a rule
is recovered by re-fitting with the seeds, bootstrap draws and settings of
trace_tree.fit_arm. Writes one rules_<tag>_l<leaf>[_L<low>-<high>]_<arm>.json per stratum,
holding the whole tree and, for every leaf, its conditions and its held-out statistics.

    python Scripts/TraceRAG/extract_rules.py --config configs/rules-lasttoken.yaml
"""

from __future__ import annotations

import json
import __main__
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from Scripts.common.config import Config
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.TraceRAG import trace_tree as tt

# The cache was pickled by trace_tree running as __main__, so its dataclasses
# were recorded with module "__main__". Re-export them there before unpickling.
for _n in dir(tt):
    _o = getattr(tt, _n)
    if isinstance(_o, type):
        setattr(__main__, _n, _o)


def analyse(step: Config, full: list, target: str, keep_answerable: bool | None,
            keep_layers: tuple, n_features: int, out_dir: Path) -> None:
    anchor, window, min_leaf = step.anchor, step.window, step.min_samples_leaf
    screen_layers = step.screen_layers
    print(f"\narm: {step.tag} {anchor} {window}tok, {target}   max_depth={step.max_depth}  "
          f"min_samples_leaf={min_leaf}  screen_layers={screen_layers}")
    cache = tt.keep_prompts(full, keep_answerable)
    X_train, y_train, X_val, y_val, X_test, y_test = tt.load_data(
        cache, anchor, window, step.min_activation)
    allowed = None
    if screen_layers is not None:
        allowed = tt.screen_layer_columns(screen_layers, keep_layers, n_features)

    def name(col):
        d = tt._decode_column(col, n_features, keep_layers[0])
        return "L%d/%d" % (d["layer"], d["feature"])

    fits = []
    for run in range(step.runs):
        rng = np.random.default_rng(step.random_seed + run)
        boot = np.concatenate([rng.choice(np.flatnonzero(y_train == v),
                                          size=np.count_nonzero(y_train == v), replace=True)
                               for v in np.unique(y_train)])
        rng.shuffle(boot)
        screened = tt.screen(step, X_train[boot], y_train[boot], allowed)
        clf = DecisionTreeClassifier(max_depth=step.max_depth, class_weight="balanced",
                                     min_samples_leaf=min_leaf, random_state=step.random_seed + run,
                                     ccp_alpha=0.0)
        clf.fit(X_train[boot][:, screened], y_train[boot])
        auc = roc_auc_score(y_test, clf.predict_proba(X_test[:, screened])[:, 1])
        fits.append((float(auc), run, clf, screened))
    fits.sort(key=lambda f: f[0])
    auc, run, clf, screened = fits[len(fits) // 2]
    print("representative run %d, test ROC-AUC %.4f (median of %d; all-run range %.4f-%.4f)"
          % (run, auc, step.runs, fits[0][0], fits[-1][0]), flush=True)

    t = clf.tree_
    leaf_of_test = clf.apply(X_test[:, screened])
    export = {"arm": target, "tag": step.tag, "anchor": anchor, "window": window,
              "screen_layers": screen_layers, "keep_layers": list(keep_layers),
              "run": run, "auc": auc, "max_depth": step.max_depth,
              "min_samples_leaf": min_leaf, "n_test": int(len(y_test)),
              "prevalence": float(y_test.mean()), "rules": [],
              "tree": {"feature": [name(int(screened[f])) if f >= 0 else None for f in t.feature],
                       "threshold": [float(x) for x in t.threshold],
                       "left": [int(x) for x in t.children_left],
                       "right": [int(x) for x in t.children_right],
                       "n": [int(x) for x in t.n_node_samples],
                       "value": [[float(v) for v in t.value[i][0]] for i in range(t.node_count)]}}

    def walk(node, conds):
        if t.children_left[node] == -1:
            mask = leaf_of_test == node
            n_te = int(mask.sum()); hall = int(y_test[mask].sum())
            export["rules"].append({
                "node": int(node),
                "conds": conds,
                "train_n": int(t.n_node_samples[node]),
                "predicts": int(np.argmax(t.value[node][0])),
                "test_n": n_te, "test_hallucinated": hall,
                "test_precision": (hall / n_te) if n_te else None})
            return
        f = name(int(screened[t.feature[node]]))
        walk(t.children_left[node],  conds + [{"feature": f, "fires": False}])
        walk(t.children_right[node], conds + [{"feature": f, "fires": True}])
    walk(0, [])

    thresholds = sorted({round(float(x), 4) for f, x in zip(t.feature, t.threshold) if f >= 0})
    export["thresholds"] = thresholds
    print("thresholds used: %s" % thresholds)
    print("test rows %d, prevalence %.4f, leaves %d"
          % (len(y_test), y_test.mean(), len(export["rules"])))

    export["rules"].sort(key=lambda r: (-(r["test_precision"] or 0), -r["test_n"]))
    # The leaf floor is part of the identity: the l5, l20 and l40 arms of the
    # same window are different trees and must not overwrite each other.
    suffix = "%s_l%d" % (step.tag, min_leaf)
    if screen_layers is not None:
        suffix += "_L%d-%d" % (screen_layers[0], screen_layers[1])
    out = out_dir / ("rules_%s_%s.json" % (suffix, target))
    out.write_text(json.dumps(export, indent=1))
    print("-> " + str(out), flush=True)


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.tree_cache,
        output_path=layout.tree_rules,
    )
    print(f"in:     {paths.pipeline_path}")
    print(f"out:    {paths.output_path}")
    layout.snapshot_config()
    paths.output_path.mkdir(parents=True, exist_ok=True)

    # The cache geometry is a property of the file, not of the current config.
    meta = json.loads(tt.cache_meta_path(paths.pipeline_path).read_text())
    keep_layers = tuple(meta["keep_layers"])
    n_features = int(meta["n_features"])
    print("cache geometry: keep_layers %s, %d features/layer"
          % (list(keep_layers), n_features), flush=True)

    print("loading cache ...", flush=True)
    full = torch.load(paths.pipeline_path, map_location="cpu", weights_only=False)
    print("cache: %d prompts" % len(full), flush=True)

    for target, flag in (("all", None), ("answerable", True), ("unanswerable", False)):
        analyse(step, full, target, flag, keep_layers, n_features, paths.output_path)


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
