"""Step 6: hallucination classifier over sentence-level internal states.

    python Scripts/baseline_clf.py
    python Scripts/baseline_clf.py --config configs/palma.yaml

Reads step 5's ``.npz`` of per-sentence feature blocks plus its row-aligned
``-sentences.jsonl`` sidecar, trains one MLP per entry in
``classifier.feature_sets``, and writes every run's metrics to
``06_classifier/results.json``. Best weights per feature set land next to it as
``model-<feature_set>.pt``.

The architecture follows HalluRAG (F4biian/HalluRAG, classification/hallu_clf.py):
a 256/128/64/1 MLP over concatenated internal-state blocks. Training and
evaluation deliberately differ:

  * the net emits logits, trained with BCEWithLogitsLoss - stable, and its
    pos_weight handles the label imbalance without touching the data
  * splits are grouped by user_prompt_index, so the answerable and unanswerable
    variant of one prompt can never straddle train and test
  * the feature scaler is fit on train only
  * the decision threshold is chosen on validation and applied unchanged to
    test, and one threshold drives every P/R/F1 so a row is self-consistent
  * balancing touches the training split only; val and test stay as the data is
  * negative-class ("grounded") curves are scored with 1 - p, not p
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, TensorDataset

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# classifier.threshold_metric -> the score maximised when picking the threshold.
THRESHOLD_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "mcc": matthews_corrcoef,
    "cohen_kappa": cohen_kappa_score,
    "accuracy": accuracy_score,
    "f1_hallucinated": lambda t, p: f1_score(t, p, pos_label=1, zero_division=0),
    "f1_grounded": lambda t, p: f1_score(t, p, pos_label=0, zero_division=0),
}


# --- model ---------------------------------------------------------------------


class HalluragClassifier(nn.Module):
    """MLP emitting one logit per sentence. Sigmoid is applied for reporting only."""

    def __init__(self, input_size: int, hidden_sizes: Iterable[int] = (256, 128, 64),
                 dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Dropout(p=dropout)]
        prev = input_size
        for width in hidden_sizes:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(p=dropout)]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# --- data ----------------------------------------------------------------------


def load_states(states_path: Path, feature_set: str) -> tuple[np.ndarray, list[dict]]:
    """Feature matrix for one '&'-joined feature set, plus the row-aligned index.

    Row i of every array in the .npz is line i of the sentences sidecar, which is
    the only thing tying a vector to the prompt and label it came from.
    """
    sidecar = RunLayout.sentence_index(states_path)
    if not states_path.exists():
        raise SystemExit(f"No internal states at {states_path} - run step 5 first.")
    if not sidecar.exists():
        raise SystemExit(f"No sentence index at {sidecar} (expected beside the .npz).")

    with np.load(states_path) as archive:
        available = list(archive.files)
        blocks = []
        for name in feature_set.split("&"):
            name = name.strip()
            if name not in archive:
                raise SystemExit(
                    f"Feature block {name!r} not in {states_path.name}.\n"
                    f"  available: {', '.join(available)}"
                )
            blocks.append(np.asarray(archive[name], dtype=np.float32))
    X = np.concatenate(blocks, axis=1) if len(blocks) > 1 else blocks[0]

    meta = read_jsonl(sidecar)
    if len(meta) != X.shape[0]:
        raise SystemExit(
            f"{states_path.name} has {X.shape[0]} rows but {sidecar.name} has "
            f"{len(meta)} lines; they must be row-aligned."
        )
    return X, meta


def labels_from(meta: list[dict]) -> np.ndarray:
    """1 = hallucinated, 0 = grounded."""
    key = next((k for k in ("label", "hallucinated", "target") if k in meta[0]), None)
    if key is None:
        raise SystemExit(
            "No label field in the sentence index; expected one of "
            f"label/hallucinated/target.\n  available: {', '.join(sorted(meta[0]))}"
        )
    return np.array([int(bool(row[key])) for row in meta], dtype=np.int64)


def assign_splits(meta: list[dict], val_fraction: float, test_fraction: float,
                  split_seed: int) -> np.ndarray:
    """Per-row 'train'/'val'/'test', grouped by user_prompt_index.

    Sentences of one response - and both answerable variants of one prompt -
    share a group, so nothing about a test prompt can be seen during training.
    A sidecar that already declares a split is taken at its word.
    """
    declared = np.array([row.get("split") or "" for row in meta])
    if set(np.unique(declared)) >= {"train", "val", "test"}:
        return declared

    groups = np.array([str(row.get("user_prompt_index", i)) for i, row in enumerate(meta)])
    unique = np.unique(groups)
    rng = np.random.default_rng(split_seed)
    rng.shuffle(unique)

    n_test = int(round(len(unique) * test_fraction))
    n_val = int(round((len(unique) - n_test) * val_fraction))
    membership = {g: "test" for g in unique[:n_test]}
    membership.update({g: "val" for g in unique[n_test:n_test + n_val]})
    membership.update({g: "train" for g in unique[n_test + n_val:]})

    splits = np.array([membership[g] for g in groups])
    # Rows the sidecar already placed keep that placement.
    keep = np.isin(declared, ["train", "val", "test"])
    splits[keep] = declared[keep]
    return splits


def balance(X: np.ndarray, y: np.ndarray, how: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample the TRAINING split only. 'pos_weight'/'none' return it unchanged
    (pos_weight is handled in the loss, which is cheaper and does not duplicate rows)."""
    if how in ("pos_weight", "none"):
        return X, y
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(idx_pos) == 0 or len(idx_neg) == 0:
        return X, y
    if how == "oversample":
        n = max(len(idx_pos), len(idx_neg))
        pick = np.concatenate([rng.choice(idx_pos, n, replace=True),
                               rng.choice(idx_neg, n, replace=True)])
    elif how == "undersample":
        n = min(len(idx_pos), len(idx_neg))
        pick = np.concatenate([rng.choice(idx_pos, n, replace=False),
                               rng.choice(idx_neg, n, replace=False)])
    else:
        raise SystemExit(f"Unknown classifier.class_balance: {how!r}")
    rng.shuffle(pick)
    return X[pick], y[pick]


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32),
                            torch.tensor(y, dtype=torch.float32))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# --- training ------------------------------------------------------------------


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                criterion: nn.Module, optimizer: optim.Optimizer, epochs: int,
                patience: int, verbose: bool = False) -> dict[str, Any]:
    """Train with early stopping on val loss; leaves the BEST weights loaded."""
    model.to(DEVICE)
    best_loss, best_epoch, streak = float("inf"), -1, 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            running += loss.item() * inputs.size(0)
            seen += targets.size(0)

        val_loss, val_auroc = evaluate_loss(model, val_loader, criterion)
        if val_loss < best_loss:
            best_loss, best_epoch, streak = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            streak += 1

        if verbose:
            print(f"    epoch {epoch + 1:3d}/{epochs}  loss {running / max(seen, 1):.4f}  "
                  f"val_loss {val_loss:.4f}  val_auroc {val_auroc:.4f}"
                  f"{'  *' if streak == 0 else ''}")
        if streak >= patience:
            break

    model.load_state_dict(best_state)  # never return last-epoch weights
    return {"best_epoch": best_epoch, "best_val_loss": best_loss, "epochs_run": epoch + 1}


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader,
                  criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    total, seen, probs, labels = 0.0, 0, [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        logits = model(inputs)
        total += criterion(logits, targets).item() * inputs.size(0)
        seen += targets.size(0)
        probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        labels.append(targets.cpu().numpy().reshape(-1))
    y_true, y_prob = np.concatenate(labels), np.concatenate(probs)
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    return total / max(seen, 1), auroc


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """(y_true, P(hallucinated)) as 1-D float arrays."""
    model.eval().to(DEVICE)
    probs, labels = [], []
    for inputs, targets in loader:
        probs.append(torch.sigmoid(model(inputs.to(DEVICE))).cpu().numpy().reshape(-1))
        labels.append(targets.numpy().reshape(-1))
    return np.concatenate(labels), np.concatenate(probs)


# --- metrics -------------------------------------------------------------------


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray, metric: str,
                   num: int = 101) -> float:
    """Best threshold under `metric`. Run on VALIDATION, never on test."""
    score = THRESHOLD_METRICS[metric]
    grid = np.linspace(0.0, 1.0, num=num)
    return float(grid[int(np.argmax([score(y_true, (y_prob > t).astype(int)) for t in grid]))])


def get_results(y_true: np.ndarray, y_prob: np.ndarray, threshold: float,
                save_curves: bool = False) -> dict[str, Any]:
    """Threshold-free metrics, plus every threshold-dependent one at a SINGLE
    operating point so precision/recall/F1 in one row reconcile with each other."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob > threshold).astype(int)

    results: dict[str, Any] = {
        "threshold": threshold,
        "n": int(y_true.size),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "auc_pr_hallucinated": float(average_precision_score(y_true, y_prob)),
        # the negative class must be scored with 1 - p, or the curve inverts
        "auc_pr_grounded": float(average_precision_score(1 - y_true, 1.0 - y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    for name, label in (("hallucinated", 1), ("grounded", 0)):
        results[f"precision_{name}"] = float(precision_score(y_true, y_pred, pos_label=label,
                                                            zero_division=0))
        results[f"recall_{name}"] = float(recall_score(y_true, y_pred, pos_label=label,
                                                      zero_division=0))
        results[f"f1_{name}"] = float(f1_score(y_true, y_pred, pos_label=label,
                                               zero_division=0))
    if save_curves:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        results |= {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                    "P_hallucinated": precision.tolist(), "R_hallucinated": recall.tolist()}
    return results


def majority_baseline(y_true: np.ndarray) -> dict[str, Any]:
    """Always-predict-majority reference, so an accuracy can be read in context."""
    y_true = np.asarray(y_true).astype(int)
    constant = float(round(float(y_true.mean())))
    return get_results(y_true, np.full(y_true.shape, constant), 0.5)


def aggregate(runs: list[dict]) -> dict[str, Any]:
    """Mean and std across seeded runs, for the scalar test metrics."""
    if not runs:
        return {}
    summary = {}
    for key, value in runs[0]["test"].items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values = [r["test"][key] for r in runs]
            summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


# --- experiment ----------------------------------------------------------------


def run_experiment(X: np.ndarray, y: np.ndarray, splits: np.ndarray, cfg: Config,
                   shuffle_labels: bool, weights_path: Path | None) -> list[dict]:
    """One feature set, `classifier.runs` differently seeded networks."""
    clf = cfg.classifier
    parts = {name: (X[splits == name], y[splits == name]) for name in ("train", "val", "test")}
    for name, (Xs, ys) in parts.items():
        if len(ys) == 0:
            raise SystemExit(f"Split {name!r} is empty - check the split fractions.")
        if len(np.unique(ys)) < 2:
            raise SystemExit(f"Split {name!r} holds only one class; cannot train or score.")

    if shuffle_labels:
        # Permute inside each split, so base rates survive and only the
        # feature-label association is destroyed.
        rng = np.random.default_rng(clf.split_seed)
        parts = {n: (Xs, rng.permutation(ys)) for n, (Xs, ys) in parts.items()}

    X_train, y_train = parts["train"]
    # Scaler fit on train only. Raw residual-stream dimensions differ by orders
    # of magnitude; an unscaled MLP over them barely trains.
    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-8

    best_overall, run_results = None, []
    for run_i in range(clf.runs):
        seed = clf.seed + run_i
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        Xb, yb = balance(X_train, y_train, clf.class_balance, seed)
        train_loader = make_loader((Xb - mean) / std, yb, clf.batch_size, shuffle=True)
        val_loader = make_loader((parts["val"][0] - mean) / std, parts["val"][1],
                                 clf.batch_size, shuffle=False)
        test_loader = make_loader((parts["test"][0] - mean) / std, parts["test"][1],
                                  clf.batch_size, shuffle=False)

        model = HalluragClassifier(X.shape[1], clf.hidden_sizes, clf.dropout).to(DEVICE)
        pos_weight = None
        if clf.class_balance == "pos_weight":
            n_pos = float((yb == 1).sum())
            pos_weight = torch.tensor([(len(yb) - n_pos) / max(n_pos, 1.0)], device=DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(model.parameters(), lr=clf.lr, weight_decay=clf.weight_decay)

        history = train_model(model, train_loader, val_loader, criterion, optimizer,
                              clf.epochs, clf.patience, clf.verbose)

        y_val, p_val = predict_proba(model, val_loader)
        threshold = tune_threshold(y_val, p_val, clf.threshold_metric)
        y_test, p_test = predict_proba(model, test_loader)

        run_results.append({
            "run": run_i,
            "seed": seed,
            **history,
            "train_size": int(len(yb)),
            "val": get_results(y_val, p_val, threshold, clf.save_curves),
            "test": get_results(y_test, p_test, threshold, clf.save_curves),
        })

        if weights_path is not None and (best_overall is None
                                         or history["best_val_loss"] < best_overall):
            best_overall = history["best_val_loss"]
            torch.save({"model_state_dict": model.state_dict(),
                        "input_size": int(X.shape[1]),
                        "hidden_sizes": list(clf.hidden_sizes),
                        "dropout": clf.dropout,
                        "threshold": threshold,
                        "scaler_mean": mean, "scaler_std": std}, weights_path)
    return run_results


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)
    clf = cfg.classifier
    states_path = layout.pick(clf.states_path, layout.internal_states)
    out_path = layout.pick(clf.output_path, layout.classifier_results)

    print(f"run:    {cfg.run_name}")
    print(f"states: {states_path}")
    print(f"out:    {out_path}")
    print(f"device: {DEVICE}")

    layout.snapshot_config()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"run_name": cfg.run_name, "model": cfg.model.name,
                               "states_path": str(states_path), "feature_sets": {}}

    for feature_set in clf.feature_sets:
        X, meta = load_states(states_path, feature_set)
        y = labels_from(meta)
        splits = assign_splits(meta, clf.val_fraction, clf.test_fraction, clf.split_seed)
        counts = {name: int((splits == name).sum()) for name in ("train", "val", "test")}
        print(f"\n{feature_set}: {X.shape[1]} dims, {X.shape[0]} sentences, "
              f"{y.mean():.1%} hallucinated, splits {counts}")

        weights_path = out_path.parent / f"model-{feature_set.replace('&', '+')}.pt"
        normal = run_experiment(X, y, splits, cfg, False, weights_path)
        entry: dict[str, Any] = {
            "input_size": int(X.shape[1]),
            "split_sizes": counts,
            "positive_rate": float(y.mean()),
            "majority_baseline": majority_baseline(y[splits == "test"]),
            "runs": normal,
            "test_summary": aggregate(normal),
            "weights": str(weights_path),
        }
        summary = entry["test_summary"]
        print(f"  test roc_auc {summary['roc_auc']['mean']:.4f} "
              f"(+/-{summary['roc_auc']['std']:.4f})  "
              f"mcc {summary['mcc']['mean']:.4f} (+/-{summary['mcc']['std']:.4f})")

        if clf.shuffle_control:
            shuffled = run_experiment(X, y, splits, cfg, True, None)
            entry["shuffled_runs"] = shuffled
            entry["shuffled_test_summary"] = aggregate(shuffled)
            control = entry["shuffled_test_summary"]["roc_auc"]["mean"]
            print(f"  shuffled-label control roc_auc {control:.4f}"
                  f"{'   <-- LEAKAGE, expected ~0.5' if control > 0.6 else ''}")

        results["feature_sets"][feature_set] = entry

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nwrote {out_path}")


def main() -> None:
    run(config_from_cli(__doc__))


if __name__ == "__main__":
    main()
