from __future__ import annotations
from collections import Counter
from itertools import combinations
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier
from scipy.sparse import csr_matrix, save_npz, vstack
import numpy as np
from tqdm import tqdm
import torch
from dataclasses import dataclass

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.common.utils import line_len
import os

# Stability statistics implemented with OpenAI Codex, based on GPT-5, on 2026-08-19.
# OpenAI. (2025). GPT-5 [Large language model]. https://developers.openai.com/api/docs/models/gpt-5

@dataclass
class PromptActivations:
    user_prompt_index: int
    answerable: bool
    split: str

    token_labels: np.ndarray

    # token_pos x (layer, transcoder feature)
    activations: csr_matrix
    @property
    def generated_text_start(self) -> int:
        return self.activations.shape[0] - len(self.token_labels)

    @property
    def hallucinated(self) -> bool:
        return bool(self.token_labels.any())

def check_cache(cfg: Config, model_key: str, in_path: str, transcoder_path: str, out_path_cache: str) -> list[PromptActivations]:
    if not cfg.rebuild_cache and out_path_cache.exists():
        print("Found cache so no need to build")
        cache = torch.load(out_path_cache, map_location="cpu", weights_only=False)
        if cache and all(prompt.generated_text_start > 0 for prompt in cache):
            return cache
        print("Cached labels do not preserve the prompt boundary; rebuilding")

    prompts = []
    keep_layers = cfg.keep_layers
    records = tqdm(iter_jsonl(in_path), total=line_len(in_path), desc="Building cache")
    with torch.inference_mode():
        for record in records:
            response = record["responses"][model_key]
            annotation = response["annotate_tokens"]

            features = torch.load(os.path.join(transcoder_path, os.path.basename(response["transcoder_features"])), map_location="cpu", weights_only=True).coalesce()

            layer, position, feature = features.indices()
            values = features.values()
            _, n_positions, n_features = features.shape

            keep = (layer >= keep_layers[0]) & (layer <= keep_layers[1])
            rows = position[keep]
            columns = (layer[keep] - keep_layers[0]) * n_features + feature[keep]
            data = torch.sign(values[keep]).to(torch.int8)

            activations = csr_matrix(
                (data.numpy(), (rows.numpy(), columns.numpy())),
                shape=(n_positions, (keep_layers[1] - keep_layers[0] + 1) * n_features),
                dtype=np.int8,
            )

            prompts.append(
                PromptActivations(
                    user_prompt_index=record["user_prompt_index"],
                    answerable=record["answerable"],
                    split=record["split"],
                    token_labels=np.array(annotation["token_labels"], dtype=np.int8),
                    activations=activations,
                )
            )
    out_path_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(prompts, out_path_cache)
    return prompts


def load_data(activations: list[PromptActivations]) -> tuple:
    X_test = []
    y_test = []
    X_train = []
    y_train = []
    X_val = []
    y_val = []
    for prompt in activations:
        feature_columns, counts = np.unique(prompt.activations.indices, return_counts=True)
        rates = csr_matrix((counts.astype(np.float32) / prompt.activations.shape[0], (np.zeros(len(feature_columns), dtype=np.int32), feature_columns)), shape=(1, prompt.activations.shape[1]))
        if prompt.split == "test":
            X_test.append(rates)
            y_test.append(prompt.hallucinated)
        elif prompt.split == "train":
            X_train.append(rates)
            y_train.append(prompt.hallucinated)
        elif prompt.split == "validation":
            X_val.append(rates)
            y_val.append(prompt.hallucinated)

    X_test = vstack(X_test)
    y_test = np.array(y_test, dtype=np.int8)
    X_train = vstack(X_train)
    y_train = np.array(y_train, dtype=np.int8)
    X_val = vstack(X_val)
    y_val = np.array(y_val, dtype=np.int8)
    return X_train, y_train, X_val, y_val, X_test, y_test

def calculate_stats(selected_per_run: list[list[int]], cache: list[PromptActivations], cfg: Config, out_path, n_features: int) -> None:
    n_runs = len(selected_per_run)
    selection_counts = Counter(column for columns in selected_per_run for column in columns)
    ordered_columns = sorted(selection_counts, key=lambda column: (-selection_counts[column], column))
    frequencies = [{"rank": rank + 1, "matrix_index": rank, "layer": int(column // n_features + cfg.keep_layers[0]), "feature": int(column % n_features), "selected_runs": selection_counts[column], "selection_frequency": selection_counts[column] / n_runs} for rank, column in enumerate(ordered_columns)]
    write_jsonl(out_path / "selection-frequency.jsonl", frequencies)

    matrix_index = {column: index for index, column in enumerate(ordered_columns)}
    matrix_rows = list(range(len(ordered_columns)))
    matrix_columns = list(range(len(ordered_columns)))
    matrix_values = [selection_counts[column] / n_runs for column in ordered_columns]
    co_selection = Counter()
    for columns in selected_per_run:
        co_selection.update(combinations(columns, 2))
    for (left, right), count in co_selection.items():
        left_index = matrix_index[left]
        right_index = matrix_index[right]
        matrix_rows.extend([left_index, right_index])
        matrix_columns.extend([right_index, left_index])
        matrix_values.extend([count / n_runs, count / n_runs])
    save_npz(out_path / "co-selection.npz", csr_matrix((matrix_values, (matrix_rows, matrix_columns)), shape=(len(ordered_columns), len(ordered_columns)), dtype=np.float32))

    regions = ("prompt", "non_hallucinated_generation", "before_hallucination", "hallucination_and_after")
    region_tokens = Counter()
    location_counts = {column: Counter() for column in ordered_columns}
    selected_columns = np.array(sorted(ordered_columns), dtype=np.int64)
    for prompt in tqdm(cache, desc="Locating stable features"):
        generated_start = prompt.generated_text_start
        n_positions = prompt.activations.shape[0]
        region_tokens["prompt"] += generated_start
        if prompt.hallucinated:
            first_hallucination = generated_start + int(np.flatnonzero(prompt.token_labels)[0])
            region_tokens["before_hallucination"] += first_hallucination - generated_start
            region_tokens["hallucination_and_after"] += n_positions - first_hallucination
        else:
            first_hallucination = None
            region_tokens["non_hallucinated_generation"] += n_positions - generated_start

        active = prompt.activations.tocoo()
        keep = np.isin(active.col, selected_columns) & (active.data != 0)
        active_rows = active.row[keep]
        active_columns = active.col[keep]
        masks = {"prompt": active_rows < generated_start}
        if first_hallucination is None:
            masks["non_hallucinated_generation"] = active_rows >= generated_start
        else:
            masks["before_hallucination"] = (active_rows >= generated_start) & (active_rows < first_hallucination)
            masks["hallucination_and_after"] = active_rows >= first_hallucination
        for region, mask in masks.items():
            columns, counts = np.unique(active_columns[mask], return_counts=True)
            for column, count in zip(columns, counts):
                location_counts[int(column)][region] += int(count)

    locations = []
    for column in ordered_columns:
        record = {"layer": int(column // n_features + cfg.keep_layers[0]), "feature": int(column % n_features), "selection_frequency": selection_counts[column] / n_runs}
        for region in regions:
            count = location_counts[column][region]
            record[f"{region}_count"] = count
            record[f"{region}_rate"] = count / region_tokens[region] if region_tokens[region] else None
        locations.append(record)
    write_jsonl(out_path / "feature-locations.jsonl", locations)

def run(cfg: Config, cache, out_path) -> None:

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(cache)

    results = []
    selected_per_run = []
    progress = tqdm(range(cfg.runs), desc="Training decision tree")
    for run_index in progress:
        random = np.random.default_rng(cfg.random_seed + run_index)
        bootstrap_rows = np.concatenate([random.choice(np.flatnonzero(y_train == label), size=np.count_nonzero(y_train == label), replace=True) for label in np.unique(y_train)])
        random.shuffle(bootstrap_rows)
        clf = DecisionTreeClassifier(max_depth=cfg.max_depth, class_weight="balanced", min_samples_leaf=cfg.min_samples_leaf, random_state=cfg.random_seed + run_index, ccp_alpha=cfg.ccp_alpha)
        clf.fit(X_train[bootstrap_rows], y_train[bootstrap_rows])
        train_score = clf.score(X_train, y_train)
        val_score = clf.score(X_val, y_val)
        test_score = clf.score(X_test, y_test)
        val_average_precision = average_precision_score(y_val, clf.predict_proba(X_val)[:, 1])
        test_average_precision = average_precision_score(y_test, clf.predict_proba(X_test)[:, 1])
        test_balanced_accuracy = balanced_accuracy_score(y_test, clf.predict(X_test))
        n_features = X_train.shape[1] // (cfg.keep_layers[1] - cfg.keep_layers[0] + 1)
        columns = sorted({int(column) for column in clf.tree_.feature if column >= 0})
        selected_per_run.append(columns)
        features = [{"layer": int(column // n_features + cfg.keep_layers[0]), "feature": int(column % n_features)} for column in columns]
        results.append({"run": run_index, "train_score": float(train_score), "val_score": float(val_score), "test_score": float(test_score), "val_average_precision": float(val_average_precision), "test_average_precision": float(test_average_precision), "test_balanced_accuracy": float(test_balanced_accuracy), "test_hallucination_rate": float(y_test.mean()), "features": features})

        progress.set_postfix(
            {
                "train_score": train_score,
                "val_score": val_score,
                "test_score": test_score,
            }
        )
    write_jsonl(out_path / "tree-results.jsonl", results)
    calculate_stats(selected_per_run, cache, cfg, out_path, n_features)

def main() -> None:
    cfg = config_from_cli(__doc__)
    tree_config = cfg.tree_config
    layout = RunLayout(cfg)
    in_path = layout.pick(tree_config.pipeline_path, layout.transcoder_features)
    transcoder_path = layout.pick(tree_config.transcoder_path, layout.transcoder_features_dir)
    out_path = layout.pick(tree_config.output_path, layout.tree_dir)
    out_path_cache = layout.pick(tree_config.cache_path, layout.tree_cache)
    model_key = cfg.model_key or cfg.model.name.rsplit("/", 1)[-1]

    cache = check_cache(cfg=tree_config,model_key=model_key,in_path=in_path,transcoder_path=transcoder_path,out_path_cache=out_path_cache)
    run(cfg=tree_config, cache=cache, out_path=out_path)


if __name__ == "__main__":
    main()
