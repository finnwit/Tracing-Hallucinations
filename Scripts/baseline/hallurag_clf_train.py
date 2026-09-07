"""Orchestration Script for baseline classifier HalluRAG from Ridder & Schilling (2024). 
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
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import load_step, resolve_paths
from Scripts.verifier import taxonomy_ragognizer as taxonomy


def load_data(model_key: str, state_names: str, split_names: list[str], path: Path, cat_left_out: list,
              answerable_filter: bool | None) -> dict[str, dict]:
    splits = {name: {"X": [], "y": [], "traits": []} for name in split_names}
    names = [name.strip() for name in state_names.split("&")]

    b_check_cat = cat_left_out is not None


    for line in iter_jsonl(path):
        # One stratum of the prompt design; None keeps every record.
        if answerable_filter is not None and bool(line["answerable"]) != answerable_filter:
            continue
        split = line.get("split")
        if b_check_cat and split in ["train", "validation"] and line["category"] in cat_left_out:
            continue
        if b_check_cat and split == "test" and line["category"] not in cat_left_out:
            continue
        split_data = splits[split]
        response = line["responses"][model_key]
        sample_log = line.get("template_sample_log") or {}
        for sentence_data in response["sentence_data"]:
            target = sentence_data["target"]
            if target is None:
                continue

            internal_states = []
            for name in names:
                internal_states.extend(sentence_data["internal_states"][name])

            split_data["X"].append(internal_states)
            split_data["y"].append(target)
            split_data["traits"].append({
                "answerable": line["answerable"],
                "information_type": line.get("information_type"),
                "category": line.get("category"),
                "amount_of_chunks": line.get("amount_of_chunks"),
                "chunk_chars_mean": line.get("chunk_chars_mean"),
                "prompt_format": sample_log.get("prompt_format"),
                "section_emb": sample_log.get("section_emb"),
                "target": target
            })

    return {
        name: {
            "X": np.asarray(split_data["X"]),
            "y": np.asarray(split_data["y"], dtype=bool),
            "traits": split_data["traits"]
        }
        for name, split_data in splits.items()
    }


def run(cfg, path, states, shuffle, checkpoints, index, random=False, cat_left_out: list= None) -> list[dict]:
    split_names = cfg.hallurag_clf_train.split_names
    answerable_filter = cfg.hallurag_clf_train.answerable_filter
    splits = load_data(config_model_key(cfg), states, split_names, path, cat_left_out, answerable_filter)

    X_train, y_train = splits["train"]["X"], splits["train"]["y"]
    X_val, y_val = splits["validation"]["X"], splits["validation"]["y"]
    X_test, y_test = splits["test"]["X"], splits["test"]["y"]

    run_results: list[dict] = []

    configured_device = cfg.model.device_map
    device = ("cuda" if configured_device == "auto" and torch.cuda.is_available() else "cpu" if configured_device == "auto" else configured_device)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=device)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32, device=device)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_batch_size = cfg.hallurag_clf_train.train_batch_size
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=cfg.hallurag_clf_train.eval_batch_size)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=cfg.hallurag_clf_train.eval_batch_size)

    if shuffle:
        mode = "shuffled"
    elif cat_left_out:
        mode = f"cat-out-{'-'.join(cat_left_out)}"
    else:
        mode = "normal"
    common_result = {
        "feature_set": states,
        "shuffled_labels": shuffle,
        "cat_left_out": cat_left_out,
        "answerable_filter": answerable_filter,
    }
    if random:
        for seed in cfg.hallurag_clf_train.random_classifier_seeds:
            random_results = get_random_classifier_results(test_loader, seed=seed)
            random_result = {
                "feature_set": None,
                "shuffled_labels": False,
                "classifier": "random",
                "seed": seed,
                "test_hallucination_rate": float(y_test.mean()),
                "test": random_results
            }
            run_results.append(random_result)
            print(f"Random classifier seed {seed}: accuracy={random_results['accuracy']:.4f}")

    description = f"Feature set {index + 1} ({mode})"
    run_range = tqdm(range(cfg.hallurag_clf_train.runs), desc=description, unit="run")
    for run_index in run_range:
        seed = cfg.hallurag_clf_train.training_seed + run_index
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


        if shuffle:
            # Permute a copy, never in place. rng.shuffle(y_train) mutated the
            # loaded split, so run k was shuffling labels run k-1 had already
            # shuffled: the permutation depended on every earlier run and no
            # single seed reproduced a single run. Both arrays are now derived
            # from y_train/y_val as loaded, so seed -> labels is one-to-one.
            rng = np.random.default_rng(cfg.hallurag_clf_train.label_shuffle_seed + run_index)
            y_train_run = rng.permutation(y_train)
            y_val_run = rng.permutation(y_val)
            y_train_tensor = torch.tensor(y_train_run, dtype=torch.float32, device=device)
            y_val_tensor = torch.tensor(y_val_run, dtype=torch.float32, device=device)
            train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=train_batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=cfg.hallurag_clf_train.eval_batch_size)
        else:
            y_train_run, y_val_run = y_train, y_val

        model = HallucinationClassifier(X_train.shape[1]).to(device)

        pos = y_train_run.sum()
        if pos == 0:
            raise ValueError("Training data contains no positive examples")
        pos_weight = torch.tensor([(len(y_train_run) - pos) / pos], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        learning_rate = cfg.hallurag_clf_train.learning_rate
        weight_decay = cfg.hallurag_clf_train.weight_decay
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        checkpoint_file = checkpoints / f"features-{index}-{mode}-seed-{seed}.pt"

        train_args = {
            "model": model,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "criterion": criterion,
            "optimizer": optimizer,
            "checkpoint_file": checkpoint_file,
            "epochs": cfg.hallurag_clf_train.epochs,
            "stop_when_not_improved_after": cfg.hallurag_clf_train.early_stopping_patience,
            "stop_when_not_improved_delta": cfg.hallurag_clf_train.early_stopping_delta
        }
        train_model(**train_args)
        load_checkpoint(checkpoint_file, model, verbose=False)

        validation_results = test_model(model, val_loader, criterion)
        thresholds = get_thresolds_from_results(validation_results)
        test_results = test_model(model, test_loader, criterion, thresholds)
        result = {
            **common_result,
            "classifier": "hallurag",
            "seed": seed,
            "checkpoint": str(checkpoint_file),
            "train_hallucination_rate": float(y_train_run.mean()),
            "validation_hallucination_rate": float(y_val_run.mean()),
            "test_hallucination_rate": float(y_test.mean()),
            "positive_class_weight": float(pos_weight.item()),
            "validation": validation_results,
            "test": test_results
        }
        run_results.append(result)
        print(f"HalluRAG seed {seed}: accuracy={test_results['accuracy']:.4f}")

    return run_results


def main() -> None:
    cfg, step, layout = load_step(__file__, __doc__)
    random_seeds = step.random_classifier_seeds
    if len(random_seeds) != 2 or len(set(random_seeds)) != 2:
            raise SystemExit("hallurag_clf_train.random_classifier_seeds must contain two different seeds")


    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
        output_path=layout.baseline_clf,
    )
    pipeline_path, output_path = paths.pipeline_path, paths.output_path
    # Default sits beside the results, so overriding output_path moves both.
    checkpoint_dir = resolve_paths(
        layout, step, checkpoint_path=output_path.parent / "checkpoints"
    ).checkpoint_path
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()

    all_results = []
    
    for feature_index, state_names in enumerate(step.internal_state_names):
        left_out_separate = []
        run_args = (cfg, pipeline_path, state_names)
        normal = run(*run_args, False, checkpoint_dir, feature_index, feature_index == 0)
        shuffled = run(*run_args, True, checkpoint_dir, feature_index)
        all_results.extend(normal)
        all_results.extend(shuffled)
        # Without held-out categories the generalisation arms are skipped.
        if step.cat_left_out:
            left_out = run(*run_args, False, checkpoint_dir, feature_index, cat_left_out=step.cat_left_out)
            for category in step.cat_left_out:
                left_out_separate.extend(run(*run_args, False, checkpoint_dir, feature_index, random=False, cat_left_out=[category]))
            all_results.extend(left_out)
            all_results.extend(left_out_separate)

    write_jsonl(output_path, all_results)
    print(f"Saved {len(all_results)} comparison results to {output_path}")

if __name__ == "__main__":
    main()
