"""Sparse-feature counterpart of the HalluRAG baseline classifier.

    python Scripts/TraceRAG/sparse_clf_train.py --config configs/palma.yaml
    ./Scripts/Palma/submit.sh TraceRAG/sparse_clf_train configs/palma.yaml

Same network, protocol and labels as Scripts/baseline/hallurag_clf_train.py (the
classifier and metrics are imported from hallurag_clf), but the input is the
transcoder feature activations at the last token of each cumulative sentence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from Scripts.baseline.hallurag_clf import (
    HallucinationClassifier,
    get_random_classifier_results,
    get_thresolds_from_results,
    load_checkpoint,
    test_model,
    train_model,
)
from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.TraceRAG.sparse_clf import SentenceCache, build_cache, dense_block, screen


def load_cache(step: Config, paths, model_key: str) -> SentenceCache:
    """Read the sentence cache, building it first if it is missing."""
    if paths.cache_path.exists() and not step.rebuild_cache:
        print(f"Loading sentence cache: {paths.cache_path}")
        return SentenceCache.from_dict(
            torch.load(paths.cache_path, map_location="cpu", weights_only=False)
        )

    print(f"Building sentence cache from {paths.pipeline_path}")
    cache = build_cache(paths.pipeline_path, model_key)
    paths.cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache.to_dict(), paths.cache_path)
    print(f"Saved sentence cache: {paths.cache_path} ({cache.n_sentences} sentences)")
    return cache


def split_masks(
    cache: SentenceCache, split_names: list[str], cat_left_out: list | None,
    answerable_filter: bool | None,
) -> dict[str, np.ndarray]:
    """Row masks per split, applying the baseline's leave-category-out rule."""
    split = np.asarray(cache.split)
    category = np.asarray([t.get("category") for t in cache.traits])
    answerable = np.asarray([bool(t.get("answerable")) for t in cache.traits])
    masks = {}
    for name in split_names:
        mask = split == name
        # One stratum of the prompt design; None keeps every record.
        if answerable_filter is not None:
            mask = mask & (answerable == answerable_filter)
        if cat_left_out:
            held = np.isin(category, list(cat_left_out))
            # Train and validate on everything but the held-out categories, then
            # test only on them - the generalisation direction the baseline uses.
            mask = mask & (~held if name in ("train", "validation") else held)
        masks[name] = mask
    return masks


def build_inputs(
    cache: SentenceCache,
    masks: dict[str, np.ndarray],
    labels: np.ndarray,
    step: Config,
) -> tuple[dict[str, np.ndarray], dict]:
    """Screen features on the training rows and materialise the selected columns."""
    selected, z, n_testable = screen(
        cache,
        masks["train"],
        labels,
        int(step.top_k),
        int(step.min_presence),
    )
    selection_info = {
        "n_testable_features": n_testable,
        "n_selected": int(len(selected)),
        "top_features": [
            {
                "layer": int(index // cache.n_features),
                "feature": int(index % cache.n_features),
                "z": float(z[index]),
            }
            for index in selected[np.argsort(-np.abs(z[selected]))][:25]
        ],
    }
    full = dense_block(cache, selected)

    info = {"screening": selection_info}
    return {name: full[mask] for name, mask in masks.items()}, info


def run_arm(
    cfg: Config,
    step: Config,
    cache: SentenceCache,
    shuffle: bool,
    checkpoints: Path,
    random: bool = False,
    cat_left_out: list | None = None,
) -> list[dict]:
    answerable_filter = step.answerable_filter
    masks = split_masks(cache, step.split_names, cat_left_out, answerable_filter)
    labels = cache.target

    y_train = labels[masks["train"]].copy()
    y_val = labels[masks["validation"]].copy()
    y_test = labels[masks["test"]].copy()

    configured_device = cfg.model.device_map
    device = (
        "cuda"
        if configured_device == "auto" and torch.cuda.is_available()
        else "cpu"
        if configured_device == "auto"
        else configured_device
    )

    if shuffle:
        mode = "shuffled"
    elif cat_left_out:
        mode = f"cat-out-{'-'.join(cat_left_out)}"
    else:
        mode = "normal"
    common_result = {
        "feature_set": "screened",
        "shuffled_labels": shuffle,
        "cat_left_out": cat_left_out,
        "answerable_filter": answerable_filter,
    }

    run_results: list[dict] = []

    description = f"Sparse ({mode})"
    for run_index in tqdm(range(step.runs), desc=description, unit="run"):
        seed = step.training_seed + run_index
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        run_labels = labels.copy()
        if shuffle:
            rng = np.random.default_rng(step.label_shuffle_seed + run_index)
            for split_name in ("train", "validation"):
                rows = np.flatnonzero(masks[split_name])
                shuffled = run_labels[rows]
                rng.shuffle(shuffled)
                run_labels[rows] = shuffled
            y_train = run_labels[masks["train"]]
            y_val = run_labels[masks["validation"]]

        # Screening runs on this run's labels, so the shuffled control re-screens.
        inputs, preparation = build_inputs(cache, masks, run_labels, step)

        tensors = {
            "train": (inputs["train"], y_train),
            "validation": (inputs["validation"], y_val),
            "test": (inputs["test"], y_test),
        }
        loaders = {}
        for split_name, (X, y) in tensors.items():
            dataset = TensorDataset(
                torch.tensor(X, dtype=torch.float32, device=device),
                torch.tensor(y, dtype=torch.float32, device=device),
            )
            loaders[split_name] = DataLoader(
                dataset,
                batch_size=step.train_batch_size
                if split_name == "train"
                else step.eval_batch_size,
                shuffle=split_name == "train",
            )

        if random and run_index == 0:
            for random_seed in step.random_classifier_seeds:
                random_results = get_random_classifier_results(
                    loaders["test"], seed=random_seed
                )
                run_results.append(
                    {
                        "feature_set": None,
                        "shuffled_labels": False,
                        "classifier": "random",
                        "seed": random_seed,
                        "test_hallucination_rate": float(y_test.mean()),
                        "test": random_results,
                    }
                )
                print(
                    f"Random classifier seed {random_seed}: "
                    f"accuracy={random_results['accuracy']:.4f}"
                )

        model = HallucinationClassifier(inputs["train"].shape[1]).to(device)

        pos = y_train.sum()
        if pos == 0:
            raise ValueError("Training data contains no positive examples")
        pos_weight = torch.tensor(
            [(len(y_train) - pos) / pos], dtype=torch.float32, device=device
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = optim.Adam(
            model.parameters(),
            lr=step.learning_rate,
            weight_decay=step.weight_decay,
        )
        checkpoint_file = checkpoints / f"sparse-0-{mode}-seed-{seed}.pt"

        train_model(
            model=model,
            train_loader=loaders["train"],
            val_loader=loaders["validation"],
            criterion=criterion,
            optimizer=optimizer,
            checkpoint_file=checkpoint_file,
            epochs=step.epochs,
            stop_when_not_improved_after=step.early_stopping_patience,
            stop_when_not_improved_delta=step.early_stopping_delta,
            verbose=False,
        )
        load_checkpoint(checkpoint_file, model, verbose=False)

        validation_results = test_model(model, loaders["validation"], criterion)
        thresholds = get_thresolds_from_results(validation_results)
        test_results = test_model(model, loaders["test"], criterion, thresholds)
        run_results.append(
            {
                **common_result,
                "classifier": "sparse",
                "seed": seed,
                "checkpoint": str(checkpoint_file),
                "input_size": int(inputs["train"].shape[1]),
                "preparation": preparation,
                "train_hallucination_rate": float(y_train.mean()),
                "validation_hallucination_rate": float(y_val.mean()),
                "test_hallucination_rate": float(y_test.mean()),
                "positive_class_weight": float(pos_weight.item()),
                "validation": validation_results,
                "test": test_results,
            }
        )
        print(
            f"Sparse seed {seed}: accuracy={test_results['accuracy']:.4f}, "
            f"roc_auc={test_results['roc_auc_hallucinated']:.4f}"
        )

    return run_results


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.transcoder_features,
        output_path=layout.sparse_clf,
        cache_path=layout.sparse_clf_cache,
    )
    random_seeds = step.random_classifier_seeds
    if len(random_seeds) != 2 or len(set(random_seeds)) != 2:
        raise SystemExit("sparse_clf_train.random_classifier_seeds must contain two different seeds")

    model_key = config_model_key(cfg)
    checkpoint_dir = layout.pick(step.checkpoint_path, paths.output_path.parent / "checkpoints")

    print(f"run:         {cfg.run_name}")
    print(f"config:      {cfg.source_config}")
    print(f"model key:   {model_key}")
    print(f"in:          {paths.pipeline_path}")
    print(f"cache:       {paths.cache_path}")
    print(f"out:         {paths.output_path}")
    print(f"checkpoints: {checkpoint_dir}")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()

    cache = load_cache(step, paths, model_key)
    print(
        "sentences: %d (%d hallucinated), grid %d layers x %d features"
        % (
            cache.n_sentences,
            int(cache.target.sum()),
            cache.n_layers,
            cache.n_features,
        )
    )

    run_args = (cfg, step, cache)
    all_results = []
    all_results.extend(run_arm(*run_args, False, checkpoint_dir, True))
    all_results.extend(run_arm(*run_args, True, checkpoint_dir))
    # Without held-out categories the generalisation arms are skipped.
    if step.cat_left_out:
        all_results.extend(
            run_arm(*run_args, False, checkpoint_dir, cat_left_out=step.cat_left_out)
        )
        for category in step.cat_left_out:
            all_results.extend(
                run_arm(
                    *run_args,
                    False,
                    checkpoint_dir,
                    random=False,
                    cat_left_out=[category],
                )
            )

    write_jsonl(paths.output_path, all_results)
    print(f"Saved {len(all_results)} comparison results to {paths.output_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
