from __future__ import annotations
from sklearn.tree import DecisionTreeClassifier
from scipy.sparse import csr_matrix, vstack
import numpy as np
from tqdm import tqdm
import torch
from dataclasses import dataclass

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout
from Scripts.common.utils import line_len
import os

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
        return torch.load(out_path_cache, map_location="cpu", weights_only=False)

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

def run(cfg: Config, cache, out_path) -> None:

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(cache)

    results = []
    progress = tqdm(range(cfg.runs), desc="Training decision tree")
    for run_index in progress:
        clf = DecisionTreeClassifier(max_depth=cfg.max_depth, class_weight="balanced", min_samples_leaf=cfg.min_samples_leaf, random_state=cfg.random_seed + run_index, ccp_alpha=cfg.ccp_alpha)
        clf.fit(X_train, y_train)
        train_score = clf.score(X_train, y_train)
        val_score = clf.score(X_val, y_val)
        test_score = clf.score(X_test, y_test)
        n_features = X_train.shape[1] // (cfg.keep_layers[1] - cfg.keep_layers[0] + 1)
        columns = sorted({int(column) for column in clf.tree_.feature if column >= 0})
        features = [{"layer": int(column // n_features + cfg.keep_layers[0]), "feature": int(column % n_features)} for column in columns]
        results.append({"run": run_index, "train_score": float(train_score), "val_score": float(val_score), "test_score": float(test_score), "features": features})

        progress.set_postfix(
            {
                "train_score": train_score,
                "val_score": val_score,
                "test_score": test_score,
            }
        )
    write_jsonl(out_path / "tree-results.jsonl", results)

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
