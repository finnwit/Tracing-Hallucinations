"""Category-only control for the prompt-final-token trees.

    python Scripts/TraceRAG/category_control.py --config configs/category-control-all.yaml

Scores every test response by its prompt category alone, on the same splits, label and
prevalence-adjusted PR-AUC as the trees: once with each category's hallucination rate in
the training resample, once with a decision tree on the one-hot category. Rows are rebuilt
from the transcoder-features JSONL rather than from the trace_tree prompt cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.common.utils import anchor_index
from Scripts.TraceRAG.trace_tree import average_precision_at_prevalence

SPLITS = ("train", "validation", "test")


def has_locatable_sentence(response: dict) -> bool:
    """Whether trace_tree's cache builder keeps this response: some sentence has a target
    and its last character maps onto a generated token."""
    annotation = response["annotate_tokens"]
    offsets = annotation["token_offsets"]
    text_length = len(annotation["generated_text"])
    for entry in response.get("sentence_data") or []:
        if entry.get("target") is None:
            continue
        if anchor_index(offsets, min(len(entry["cum_sentence"]), text_length)) is not None:
            return True
    return False


def load_rows(records_path: Path, model_key: str, keep_answerable: bool | None) -> dict:
    """Per-response split, category and verdict (any generated token flagged), in file order."""
    split, category, label = [], [], []
    kept = skipped = filtered = 0
    with records_path.open() as handle:
        for line in handle:
            record = json.loads(line)
            response = record["responses"][model_key]
            if not has_locatable_sentence(response):
                skipped += 1
                continue
            kept += 1
            if keep_answerable is not None and bool(record["answerable"]) is not keep_answerable:
                filtered += 1
                continue
            split.append(record["split"])
            category.append(record["category"])
            label.append(bool(np.asarray(response["annotate_tokens"]["token_labels"], dtype=np.int8).any()))
    print(f"cached {kept} responses ({skipped} had no labelled sentence with a locatable anchor)")
    if keep_answerable is not None:
        name = "answerable" if keep_answerable else "unanswerable"
        print(f"prompts = {name} only: {kept - filtered} of {kept}")
    return {
        "split": np.asarray(split),
        "category": np.asarray(category),
        "y": np.asarray(label, dtype=np.int8),
    }


def bootstrap_rows(y_train: np.ndarray, seed: int) -> np.ndarray:
    """The resample of trace_tree.fit_arm: class-stratified, with replacement, shuffled."""
    random = np.random.default_rng(seed)
    rows = np.concatenate([
        random.choice(np.flatnonzero(y_train == value), size=np.count_nonzero(y_train == value), replace=True)
        for value in np.unique(y_train)
    ])
    random.shuffle(rows)
    return rows


def category_rate_scores(categories_train, y_train, categories_test) -> np.ndarray:
    """Score each test response with its category's training rate (overall rate if unseen)."""
    fallback = float(y_train.mean())
    rate = {}
    for value in np.unique(categories_train):
        mask = categories_train == value
        rate[value] = float(y_train[mask].mean())
    return np.asarray([rate.get(value, fallback) for value in categories_test], dtype=np.float64)


def summarise(name: str, values: list[float], target_prevalence: float) -> dict:
    array = np.asarray(values, dtype=np.float64)
    row = {
        "arm": name,
        "runs": int(array.size),
        "target_prevalence": target_prevalence,
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "p2.5": float(np.percentile(array, 2.5)),
        "p97.5": float(np.percentile(array, 97.5)),
        "min": float(array.min()),
        "max": float(array.max()),
    }
    print(f"{name}: PR-AUC* {row['mean']:.4f} [{row['p2.5']:.4f}, {row['p97.5']:.4f}] "
          f"(median {row['median']:.4f}, sd {row['sd']:.4f}, {row['runs']} runs)")
    return row


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.transcoder_features,
        output_path=layout.category_control,
    )
    model_key = config_model_key(cfg)
    keep_answerable = step.keep_answerable
    print(f"in:     {paths.pipeline_path}")
    print(f"out:    {paths.output_path}")

    data = load_rows(paths.pipeline_path, model_key, keep_answerable)

    masks = {name: data["split"] == name for name in SPLITS}
    for name in SPLITS:
        y = data["y"][masks[name]]
        print(f"{name}: {len(y)} rows, {int(y.sum())} hallucinated ({y.mean():.1%})")

    y_train, categories_train = data["y"][masks["train"]], data["category"][masks["train"]]
    y_test, categories_test = data["y"][masks["test"]], data["category"][masks["test"]]

    categories = sorted(set(data["category"].tolist()))
    print(f"{len(categories)} categories; train rate per category:")
    for value in categories:
        mask = categories_train == value
        held = categories_test == value
        print(f"  {value:<24} train n={int(mask.sum()):4d} rate={y_train[mask].mean() if mask.any() else float('nan'):.4f}"
              f"   test n={int(held.sum()):4d} pos={int(y_test[held].sum()):3d}")

    one_hot_index = {value: index for index, value in enumerate(categories)}

    def one_hot(values: np.ndarray) -> np.ndarray:
        matrix = np.zeros((len(values), len(categories)), dtype=np.float32)
        for row, value in enumerate(values):
            matrix[row, one_hot_index[value]] = 1.0
        return matrix

    X_train_oh, X_test_oh = one_hot(categories_train), one_hot(categories_test)

    a2a, a2b = [], []
    for run in range(step.runs):
        rows = bootstrap_rows(y_train, step.random_seed + run)
        y_run, categories_run = y_train[rows], categories_train[rows]

        a2a.append(average_precision_at_prevalence(
            y_test, category_rate_scores(categories_run, y_run, categories_test), step.target_prevalence))

        clf = DecisionTreeClassifier(max_depth=step.max_depth, class_weight="balanced",
                                     min_samples_leaf=step.min_samples_leaf,
                                     random_state=step.random_seed + run, ccp_alpha=0.0)
        clf.fit(X_train_oh[rows], y_run)
        a2b.append(average_precision_at_prevalence(
            y_test, clf.predict_proba(X_test_oh)[:, 1], step.target_prevalence))

    summary = [summarise("A2a category-rate ranking", a2a, step.target_prevalence),
               summarise("A2b one-hot(category) tree", a2b, step.target_prevalence)]

    layout.snapshot_config()
    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.output_path.write_text(json.dumps({
        "records": str(paths.pipeline_path),
        "model_key": model_key,
        "keep_answerable": keep_answerable,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_hallucination_rate": float(y_test.mean()),
        "categories": categories,
        "summary": summary,
    }, indent=2))
    print(f"wrote {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
