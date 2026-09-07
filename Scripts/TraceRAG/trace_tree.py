"""Decision Tree to help with finding relevant sparse transcoder features for hallucination detection. Meinshasuen & Bühlmann

    python Scripts/TraceRAG/trace_tree.py --config configs/<x>.yaml
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import load_step, resolve_paths
from Scripts.common.utils import anchor_index, line_len

# Stability statistics implemented with OpenAI Codex, based on GPT-5, on 2026-08-19.
# OpenAI. (2025). GPT-5 [Large language model]. https://developers.openai.com/api/docs/models/gpt-5

# Where lp0 sits, and with it what one training row is (see PromptActivations.windows).
LP_ANCHORS = ("sentence_end", "request_end")

# The anchors whose window is one per response rather than one per sentence.
RESPONSE_ANCHORS = ("request_end",)


def _decode_column(column: int, n_features: int, first_layer: int) -> dict:
    """A column back to the (layer, feature) it stands for: one run of features per layer."""
    return {
        "layer": int(int(column) // n_features + first_layer),
        "feature": int(int(column) % n_features),
    }


@dataclass
class PromptActivations:
    # user_prompt_index only joins a cached row back to its record; answerable is
    # what keep_prompts() filters on.
    user_prompt_index: int
    answerable: bool

    split: str

    token_labels: np.ndarray
    # One (anchor, target) pair per cumulative sentence: the index within
    # token_labels of the token holding the sentence's last character, and the
    # sentence's hallucination label. Unlabelled sentences are dropped.
    sentences: list[tuple[int, bool]]

    # token_pos x (layer, transcoder feature)
    activations: csr_matrix

    @property
    def hallucinated(self) -> bool:
        """Response-level: did the verifier flag any token at all."""
        return bool(self.token_labels.any())

    @property
    def response_start(self) -> int:
        """Row of the first generated token."""
        return self.activations.shape[0] - len(self.token_labels)

    @property
    def window_start(self) -> int:
        """Row every sentence window opens on: the one before the first generated token.

        That row's forward pass emitted the first generated token.
        """
        return max(0, self.response_start - 1)

    @staticmethod
    def _span(floor: int, end: int, last_positions: int | None) -> tuple[int, int]:
        """Rows [start, end) keeping at most the final `last_positions` of them.

        lp0 is the row at end - 1. The window is clamped at `floor`.
        """
        start = floor if not last_positions else max(floor, end - last_positions)
        return start, end

    def windows(self, lp_anchor: str, last_positions: int | None):
        """(start, end, label) for every row this response contributes.

        The anchor decides where lp0 sits and what a row is:

        sentence_end - lp0 is each cumulative sentence's last token. One row per
            sentence, labelled with that sentence's target.
        request_end - lp0 is the last prompt row, the forward pass that emitted
            the first generated token. One row per response, labelled with the
            response verdict. Nothing generated is in the window.
        """
        if lp_anchor == "sentence_end":
            for anchor, target in self.sentences:
                start, end = self._span(self.window_start, self.response_start + anchor + 1, last_positions)
                yield start, end, target
        elif lp_anchor == "request_end":
            # Floor 0: window_start is lp0 here, so the window grows back through the prompt.
            start, end = self._span(0, self.response_start, last_positions)
            yield start, end, self.hallucinated
        else:
            raise ValueError(f"trace_tree.lp_anchor must be one of {LP_ANCHORS}, got {lp_anchor!r}")


def _fire_rates(X_train, y_train, columns, n_features: int, first_layer: int) -> list[dict]:
    """Mean fire rate per class for each of `columns`, in that order.

    The per-run feature list and the selection-frequency table share these fields.
    """
    grounded_rates = np.asarray(X_train[y_train == 0][:, columns].mean(axis=0)).ravel()
    hallucinated_rates = np.asarray(X_train[y_train == 1][:, columns].mean(axis=0)).ravel()
    return [{**_decode_column(column, n_features, first_layer), "grounded_mean_fire_rate": float(grounded_rate), "hallucinated_mean_fire_rate": float(hallucinated_rate), "fire_rate_difference": float(hallucinated_rate - grounded_rate), "higher_fire_rate": "hallucinated" if hallucinated_rate > grounded_rate else "grounded" if hallucinated_rate < grounded_rate else "equal"} for column, grounded_rate, hallucinated_rate in zip(columns, grounded_rates, hallucinated_rates)]


def _sentences(response: dict, n_positions: int, response_start: int) -> list[tuple[int, bool]]:
    """(anchor token, target) per labelled cumulative sentence, anchored as in sparse_clf."""
    annotation = response["annotate_tokens"]
    offsets = annotation["token_offsets"]
    text_length = len(annotation["generated_text"])

    found = []
    for entry in response.get("sentence_data") or []:
        if entry.get("target") is None:
            continue
        anchor = anchor_index(offsets, min(len(entry["cum_sentence"]), text_length))
        if anchor is None or not 0 <= response_start + anchor < n_positions:
            continue
        found.append((int(anchor), bool(entry["target"])))
    return found


# The cache geometry is written beside the pickle, which holds only the matrices,
# so a keep_layers that differs from the one it was built with is caught.
CACHE_META_SUFFIX = ".meta.json"


def cache_meta_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + CACHE_META_SUFFIX)


def write_cache_meta(cache_path: Path, keep_layers, n_features: int, model_key: str) -> None:
    cache_meta_path(cache_path).write_text(json.dumps({
        "keep_layers": [int(keep_layers[0]), int(keep_layers[1])],
        "n_features": int(n_features),
        "block_width": int((keep_layers[1] - keep_layers[0] + 1) * n_features),
        "model_key": model_key,
    }, indent=1))


def check_cache_geometry(cache_path: Path, cfg: Config, block_width: int) -> tuple[list[int], int]:
    """The (keep_layers, n_features) the cache was built with."""
    meta_path = cache_meta_path(cache_path)
    configured = [int(cfg.keep_layers[0]), int(cfg.keep_layers[1])]
    n_layers = configured[1] - configured[0] + 1
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        stored = [int(v) for v in meta["keep_layers"]]
        if stored != configured:
            raise ValueError(
                f"trace_tree.keep_layers is {configured} but {cache_path.name} was built with "
                f"{stored}. Set keep_layers to {stored} to read it, or set rebuild_cache: true."
            )
        return stored, int(meta["n_features"])
    # No sidecar: block_width alone does not tell the layer count from the feature count.
    if block_width % n_layers:
        raise ValueError(f"cache block_width {block_width} is not divisible by {n_layers} layers")
    print(f"WARNING: {cache_path.name} has no {CACHE_META_SUFFIX}; reading it as "
          f"{configured} x {block_width // n_layers} features. Rebuild the cache if that is wrong.")
    return configured, block_width // n_layers


def check_cache(cfg: Config, model_key: str, in_path: Path, transcoder_path: Path, out_path_cache: Path) -> list[PromptActivations]:
    if not cfg.rebuild_cache and out_path_cache.exists():
        print("Found cache so no need to build")
        cache = torch.load(out_path_cache, map_location="cpu", weights_only=False)
        if cache and all(prompt.response_start > 0 and hasattr(prompt, "sentences")
                         and prompt.activations.dtype == np.float32 for prompt in cache):
            return cache
        # Older caches carry no sentence anchors or store int8 signs instead of activations.
        print("Cached prompts have no sentence anchors, or hold signs not activations; rebuilding")

    prompts = []
    keep_layers = cfg.keep_layers
    skipped = 0
    records = tqdm(iter_jsonl(in_path), total=line_len(in_path), desc="Building cache")
    with torch.inference_mode():
        for record in records:
            response = record["responses"][model_key]
            annotation = response["annotate_tokens"]

            features = torch.load(transcoder_path / Path(response["transcoder_features"]).name, map_location="cpu", weights_only=True).coalesce()

            layer, position, feature = features.indices()
            values = features.values()
            _, n_positions, n_features = features.shape

            keep = (layer >= keep_layers[0]) & (layer <= keep_layers[1])
            rows = position[keep]
            columns = (layer[keep] - keep_layers[0]) * n_features + feature[keep]
            # The activation itself, not its sign; min_activation is applied per window.
            data = values[keep].to(torch.float32)

            activations = csr_matrix(
                (data.numpy(), (rows.numpy(), columns.numpy())),
                shape=(n_positions, (keep_layers[1] - keep_layers[0] + 1) * n_features),
                dtype=np.float32,
            )

            token_labels = np.array(annotation["token_labels"], dtype=np.int8)
            sentences = _sentences(response, n_positions, n_positions - len(token_labels))
            if not sentences:
                skipped += 1
                continue
            prompts.append(
                PromptActivations(
                    user_prompt_index=record["user_prompt_index"],
                    answerable=record["answerable"],
                    split=record["split"],
                    token_labels=token_labels,
                    sentences=sentences,
                    activations=activations,
                )
            )
    if skipped:
        print(f"{skipped} responses had no labelled sentence with a locatable anchor")
    print(f"cached {len(prompts)} responses, {sum(len(p.sentences) for p in prompts)} sentences")
    out_path_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(prompts, out_path_cache)
    write_cache_meta(out_path_cache, keep_layers, n_features, model_key)
    return prompts


def window_features(prompt: PromptActivations, start: int, end: int,
                    min_activation: float = 0.0) -> csr_matrix:
    """One row: the fraction of window positions at which each feature was active.

    A feature is active when its activation is above `min_activation`, which
    keeps numerical dust out of the count. Explicit zeros never count.
    """
    window = prompt.activations[start:end]
    width = prompt.activations.shape[1]
    n_rows = window.shape[0]

    if min_activation > 0:
        # copy(): the slice may share its buffers with the cached matrix.
        window = window.copy()
        window.data = np.where(window.data > min_activation, window.data, 0.0)
        window.eliminate_zeros()

    columns, counts = np.unique(window.indices[window.data != 0], return_counts=True)
    values = counts.astype(np.float32) / n_rows
    return csr_matrix(
        (values, (np.zeros(len(columns), dtype=np.int32), columns.astype(np.int64))),
        shape=(1, width),
    )


def keep_prompts(cache: list[PromptActivations], keep_answerable: bool | None) -> list[PromptActivations]:
    """The prompts a run sees: all (null), the answerable ones (true) or the unanswerable ones (false)."""
    if keep_answerable is None:
        return cache
    if not isinstance(keep_answerable, bool):
        raise ValueError(f"trace_tree.keep_answerable must be null, true or false, got {keep_answerable!r}")
    kept = [prompt for prompt in cache if bool(prompt.answerable) is keep_answerable]
    name = "answerable" if keep_answerable else "unanswerable"
    print(f"prompts = {name} only: {len(kept)} of {len(cache)}, "
          f"{sum(len(prompt.sentences) for prompt in kept)} sentences")
    if not kept:
        raise SystemExit(f"No {name} prompts in the cache; nothing to train on.")
    return kept


def load_data(activations: list[PromptActivations], lp_anchor: str, last_positions: int | None,
              min_activation: float = 0.0) -> tuple:
    """Fire rates per row; PromptActivations.windows() decides what a row is."""
    splits = {name: ([], []) for name in ("train", "validation", "test")}
    for prompt in activations:
        if prompt.split not in splits:
            continue
        rows, labels = splits[prompt.split]
        for start, end, target in prompt.windows(lp_anchor, last_positions):
            rows.append(window_features(prompt, start, end, min_activation))
            labels.append(target)

    empty = [name for name, (rows, _) in splits.items() if not rows]
    if empty:
        raise SystemExit(
            f"No rows left in split(s) {', '.join(empty)}. Narrowing "
            f"keep_answerable can empty a split on a small run; widen it or "
            f"check that the input JSONL still carries sentence_data."
        )

    X_train, y_train = vstack(splits["train"][0]), np.array(splits["train"][1], dtype=np.int8)
    X_val, y_val = vstack(splits["validation"][0]), np.array(splits["validation"][1], dtype=np.int8)
    X_test, y_test = vstack(splits["test"][0]), np.array(splits["test"][1], dtype=np.int8)
    for name, y in (("train", y_train), ("validation", y_val), ("test", y_test)):
        print(f"{name}: {len(y)} rows, {int(y.sum())} hallucinated ({y.mean():.1%})")
    return X_train, y_train, X_val, y_val, X_test, y_test

def calculate_stats(selected_per_run: list[list[int]], out_path, n_features: int, X_train, y_train, first_layer: int, suffix: str = "") -> None:
    n_runs = len(selected_per_run)
    selection_counts = Counter(column for columns in selected_per_run for column in columns)
    ordered_columns = sorted(selection_counts, key=lambda column: (-selection_counts[column], column))
    rates = _fire_rates(X_train, y_train, ordered_columns, n_features, first_layer)
    frequencies = [{"rank": rank + 1, "matrix_index": rank, "selected_runs": selection_counts[column], "selection_frequency": selection_counts[column] / n_runs, **row} for rank, (column, row) in enumerate(zip(ordered_columns, rates))]
    write_jsonl(out_path / f"selection-frequency{suffix}.jsonl", frequencies)


def average_precision_at_prevalence(y_true, scores, target_prevalence: float) -> float:
    """Average precision this ranking would score at a different class balance.

    PR-AUC has the prevalence as its chance floor, so splits with different
    hallucination rates are not comparable on it. The ROC curve does not move
    with prevalence, so the measured ROC is kept and the classes re-mixed at a
    common rate p':

        precision(t) = TPR(t) p' / (TPR(t) p' + FPR(t) (1 - p'))
        recall(t)    = TPR(t)

    Precision is integrated over recall as a step sum, as average_precision_score does.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores, drop_intermediate=False)
    prior = float(target_prevalence)
    positives = true_positive_rate * prior
    negatives = false_positive_rate * (1.0 - prior)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(positives + negatives > 0, positives / (positives + negatives), 0.0)
    # Step sum, matching sklearn: sum over (R_n - R_{n-1}) * P_n. The first point
    # sits at recall 0 and contributes nothing, so its undefined precision is moot.
    return float(np.sum(np.diff(true_positive_rate) * precision[1:]))


def screen_layer_columns(screen_layers, keep_layers, n_features: int) -> np.ndarray:
    """Columns of the layer band [low, high], inclusive.

    Applied at screen time, so the cache keeps its full keep_layers and every
    column index keeps its meaning.
    """
    low, high = int(screen_layers[0]), int(screen_layers[1])
    if not keep_layers[0] <= low <= high <= keep_layers[1]:
        raise ValueError(f"trace_tree.screen_layers {[low, high]} must sit inside keep_layers {list(keep_layers)}")
    start = (low - keep_layers[0]) * n_features
    stop = (high + 1 - keep_layers[0]) * n_features
    return np.arange(start, stop, dtype=np.int64)


def screen(cfg: Config, X_train, y_train, allowed: np.ndarray | None = None) -> np.ndarray:
    # currently only if fired not how often.
    # min_activation was already applied in window_features, so a stored value means the
    # feature cleared it somewhere in the window.
    present = (X_train > 0).astype(np.float32).tocsc()

    positive = y_train == 1
    negative = y_train == 0
    num_positive = positive.sum()
    num_negative = negative.sum()

    fired_positive = np.asarray(present[positive].sum(axis=0)).ravel()
    fired_negative = np.asarray(present[negative].sum(axis=0)).ravel()

    rates_positive = fired_positive / num_positive
    rates_negative = fired_negative / num_negative
    #two-proportion z-test for difference in proportions
    pooled = (fired_positive + fired_negative) / (num_positive + num_negative)
    se = np.sqrt(pooled * (1 - pooled) * (1 / num_positive + 1 / num_negative))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (rates_positive - rates_negative) / se, 0.0)
    z = np.where(fired_positive + fired_negative >= cfg.min_presence, z, 0.0)
    # Masking z instead of slicing X keeps every column index meaning the same.
    if allowed is not None:
        keep = np.zeros(z.shape, dtype=bool)
        keep[allowed[allowed < z.size]] = True
        z = np.where(keep, z, 0.0)

    order = np.argsort(-np.abs(z))[:cfg.top_k]
    return np.sort(order[np.abs(z[order]) > 0])

def fit_arm(cfg: Config, splits, n_features: int, shuffle_labels: bool, first_layer: int, allowed: np.ndarray | None = None) -> tuple[list[dict], list[list[int]]]:
    """One arm of bootstrap runs: the real labels, or the shuffled control.

    Returns the per-run results and the columns each run's tree selected.
    """
    X_train, y_train, _, y_val, X_test, y_test = splits
    results, selected_per_run = [], []
    label = "shuffled labels (null control)" if shuffle_labels else "real labels"
    progress = tqdm(range(cfg.runs), desc=f"Decision tree, {label}")
    for run_index in progress:
        # A fresh permutation per run. Test labels are never permuted, and the screen
        # below runs on the permuted labels, so the control sees no real signal.
        y_train_run, y_val_run = y_train, y_val
        if shuffle_labels:
            shuffler = np.random.default_rng(cfg.label_shuffle_seed + run_index)
            y_train_run = shuffler.permutation(y_train)
            y_val_run = shuffler.permutation(y_val)

        random = np.random.default_rng(cfg.random_seed + run_index)
        bootstrap_rows = np.concatenate([random.choice(np.flatnonzero(y_train_run == label_value), size=np.count_nonzero(y_train_run == label_value), replace=True) for label_value in np.unique(y_train_run)])
        random.shuffle(bootstrap_rows)

        screened = screen(cfg, X_train[bootstrap_rows], y_train_run[bootstrap_rows], allowed)

        clf = DecisionTreeClassifier(max_depth=cfg.max_depth, class_weight="balanced", min_samples_leaf=cfg.min_samples_leaf, random_state=cfg.random_seed + run_index, ccp_alpha=cfg.ccp_alpha)
        clf.fit(X_train[bootstrap_rows][:, screened], y_train_run[bootstrap_rows])
        test_scores = clf.predict_proba(X_test[:, screened])[:, 1]
        test_roc_auc = roc_auc_score(y_test, test_scores)
        # None when target_prevalence is null.
        test_average_precision_at_target = (
            average_precision_at_prevalence(y_test, test_scores, cfg.target_prevalence)
            if cfg.target_prevalence is not None else None
        )

        columns = sorted({int(screened[column]) for column in clf.tree_.feature if column >= 0})
        selected_per_run.append(columns)
        results.append({"run": run_index, "test_roc_auc": float(test_roc_auc), "test_average_precision_at_target": (float(test_average_precision_at_target) if test_average_precision_at_target is not None else None), "target_prevalence": (float(cfg.target_prevalence) if cfg.target_prevalence is not None else None), "test_hallucination_rate": float(y_test.mean()), "shuffled_labels": shuffle_labels, "features": _fire_rates(X_train, y_train_run, columns, n_features, first_layer)})
    return results, selected_per_run


def run(cfg: Config, cache, out_path, cache_path) -> None:
    last_positions = cfg.last_positions
    lp_anchor = cfg.lp_anchor
    if lp_anchor not in LP_ANCHORS:
        raise ValueError(f"trace_tree.lp_anchor must be one of {LP_ANCHORS}, got {lp_anchor!r}")
    min_activation = float(cfg.min_activation)
    shuffle_control = cfg.shuffle_control

    lp0 = {
        "sentence_end": "each cumulative sentence's last token",
        "request_end": "the last prompt row, which emitted the first generated token",
    }[lp_anchor]
    span = "the whole span" if last_positions is None else f"lp{last_positions - 1}..lp0"
    unit = "response" if lp_anchor in RESPONSE_ANCHORS else "sentence"
    print(f"anchor = {lp_anchor}: lp0 is {lp0}")
    fires = "any stored value (numerical dust included)" if min_activation == 0 else f"activation > {min_activation:g}"
    print(f"window = {span}; one row per {unit}; fires = {fires}")

    cache = keep_prompts(cache, cfg.keep_answerable)

    # Pooled once and shared by both arms; the control differs only in its labels.
    splits = load_data(cache, lp_anchor, last_positions, min_activation)
    X_train, y_train = splits[0], splits[1]
    keep_layers, n_features = check_cache_geometry(cache_path, cfg, X_train.shape[1])

    allowed = None
    if cfg.screen_layers is not None:
        allowed = screen_layer_columns(cfg.screen_layers, keep_layers, n_features)
        print(f"screen_layers = {list(cfg.screen_layers)}: {len(allowed)} of {X_train.shape[1]} columns "
              f"({100 * len(allowed) / X_train.shape[1]:.2f}%) are candidates")

    # The real arm, then the null control.
    for shuffle_labels in ((False, True) if shuffle_control else (False,)):
        suffix = "-shuffled" if shuffle_labels else ""
        results, selected_per_run = fit_arm(cfg, splits, n_features, shuffle_labels, keep_layers[0], allowed)
        write_jsonl(out_path / f"tree-results{suffix}.jsonl", results)
        # Real y_train even for the control: it reports what the selected features do.
        calculate_stats(selected_per_run, out_path, n_features, X_train, y_train, keep_layers[0], suffix)


def main() -> None:
    cfg, step, layout = load_step(__file__, __doc__)
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.transcoder_features,
        output_path=layout.tree_dir,
        transcoder_path=layout.transcoder_features_dir,
        cache_path=layout.tree_cache,
    )
    model_key = config_model_key(cfg)
    print(f"in:     {paths.pipeline_path}")
    print(f"cache:  {paths.cache_path}")
    print(f"out:    {paths.output_path}")
    layout.snapshot_config()

    cache = check_cache(
        cfg=step,
        model_key=model_key,
        in_path=paths.pipeline_path,
        transcoder_path=paths.transcoder_path,
        out_path_cache=paths.cache_path,
    )
    run(cfg=step, cache=cache, out_path=paths.output_path, cache_path=paths.cache_path)


if __name__ == "__main__":
    main()
