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
from Scripts.common.config import config_from_cli
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.verifier import taxonomy_ragognizer as taxonomy

def load_data(model_name: str, state_names: str, split_names: list[str],path: Path, cat_left_out: list) -> dict[str, dict]:
    splits = {name: {"X": [], "y": [], "traits": []} for name in split_names}
    model_key = model_name.split("/")[1]
    names = [name.strip() for name in state_names.split("&")]

    b_check_cat = True if cat_left_out != None else False


    for line in iter_jsonl(path):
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
    split_names = cfg.baseline_clf.split_names
    splits = load_data(cfg.model.name, states, split_names, path, cat_left_out)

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
    train_batch_size = cfg.baseline_clf.train_batch_size
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=cfg.baseline_clf.eval_batch_size)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=cfg.baseline_clf.eval_batch_size)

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
    }
    if random:
        for seed in cfg.baseline_clf.random_classifier_seeds:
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
    run_range = tqdm(range(cfg.baseline_clf.runs), desc=description, unit="run")
    for run_index in run_range:
        seed = cfg.baseline_clf.training_seed + run_index
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


        if shuffle:
            rng = np.random.default_rng(cfg.baseline_clf.label_shuffle_seed + run_index)
            rng.shuffle(y_train)
            rng.shuffle(y_val)
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32, device=device)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=device)
            train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=train_batch_size, shuffle=True)
            val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=cfg.baseline_clf.eval_batch_size)

        model = HallucinationClassifier(X_train.shape[1]).to(device)

        pos = y_train.sum()
        if pos == 0:
            raise ValueError("Training data contains no positive examples")
        pos_weight = torch.tensor([(len(y_train) - pos) / pos], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        learning_rate = cfg.baseline_clf.learning_rate
        weight_decay = cfg.baseline_clf.weight_decay
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        checkpoint_file = checkpoints / f"features-{index}-{mode}-seed-{seed}.pt"

        train_args = {
            "model": model,
            "train_loader": train_loader,
            "val_loader": val_loader,
            "criterion": criterion,
            "optimizer": optimizer,
            "checkpoint_file": checkpoint_file,
            "epochs": cfg.baseline_clf.epochs,
            "stop_when_not_improved_after": cfg.baseline_clf.early_stopping_patience,
            "stop_when_not_improved_delta": cfg.baseline_clf.early_stopping_delta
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
            "train_hallucination_rate": float(y_train.mean()),
            "validation_hallucination_rate": float(y_val.mean()),
            "test_hallucination_rate": float(y_test.mean()),
            "positive_class_weight": float(pos_weight.item()),
            "validation": validation_results,
            "test": test_results
        }
        run_results.append(result)
        print(f"HalluRAG seed {seed}: accuracy={test_results['accuracy']:.4f}")

    return run_results


def main() -> None:
    #config
    cfg = config_from_cli()
    baseline = cfg.baseline_clf
    random_seeds = baseline.random_classifier_seeds
    if len(random_seeds) != 2 or len(set(random_seeds)) != 2:
            raise SystemExit("baseline_clf.random_classifier_seeds must contain two different seeds")


    layout = RunLayout(cfg)

    verified_default = layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION)
    pipeline_path = layout.pick(baseline.pipeline_path, verified_default)
    output_path = layout.pick(baseline.output_path, layout.baseline_clf)
    checkpoint_dir = layout.pick(baseline.checkpoint_path, output_path.parent / "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()

    all_results = []
    
    for feature_index, state_names in enumerate(baseline.internal_state_names):
        left_out_seperate=[]
        run_args = (cfg, pipeline_path, state_names)
        normal = run(*run_args, False, checkpoint_dir, feature_index, feature_index == 0)
        shuffled = run(*run_args, True, checkpoint_dir, feature_index)
        left_out = run(*run_args, False, checkpoint_dir, feature_index, cat_left_out=baseline.cat_left_out)
        for category in baseline.cat_left_out:
            left_out_seperate.extend(run(*run_args, False, checkpoint_dir, feature_index, random=False, cat_left_out=[category]))
        all_results.extend(normal)
        all_results.extend(shuffled)
        all_results.extend(left_out)
        all_results.extend(left_out_seperate)

    write_jsonl(output_path, all_results)
    print(f"Saved {len(all_results)} comparison results to {output_path}")


if __name__ == "__main__":
    main()
