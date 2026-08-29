"""Sentence-level transcoder features for the hallucination classifier.

Reads the transcoder activations at the last token of each cumulative sentence and
caches them sparsely for the sparse classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from Scripts.common.io import iter_jsonl
from Scripts.common.utils import line_len

TRAIT_KEYS = (
    "answerable",
    "information_type",
    "category",
    "amount_of_chunks",
    "chunk_chars_mean",
)


def anchor_index(offsets: list[list[int]], end: int) -> int | None:
    """The token holding the last character of a cumulative sentence.

    Nearly every sentence end lands exactly on a token boundary; the handful
    that fall inside a token are why the covering token is a fallback rather
    than an error.
    """
    for index, (_, stop) in enumerate(offsets):
        if stop == end:
            return index
    for index, (start, stop) in enumerate(offsets):
        if start < end <= stop:
            return index
    return None


@dataclass
class SentenceCache:
    """Sparse per-sentence activations in CSR-like form, plus the per-sentence traits."""

    indices: np.ndarray      # flat layer * n_features + feature, int32
    values: np.ndarray       # activation at the anchor token, float32
    offsets: np.ndarray      # row boundaries into indices/values, int64
    target: np.ndarray       # bool
    split: list[str]
    traits: list[dict]
    n_layers: int
    n_features: int

    @property
    def n_sentences(self) -> int:
        return len(self.split)

    @property
    def width(self) -> int:
        return self.n_layers * self.n_features

    def to_dict(self) -> dict[str, Any]:
        return {
            "indices": torch.from_numpy(self.indices),
            "values": torch.from_numpy(self.values),
            "offsets": torch.from_numpy(self.offsets),
            "target": torch.from_numpy(self.target),
            "split": self.split,
            "traits": self.traits,
            "n_layers": self.n_layers,
            "n_features": self.n_features,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SentenceCache":
        return cls(
            indices=data["indices"].numpy(),
            values=data["values"].numpy(),
            offsets=data["offsets"].numpy(),
            target=data["target"].numpy(),
            split=list(data["split"]),
            traits=list(data["traits"]),
            n_layers=int(data["n_layers"]),
            n_features=int(data["n_features"]),
        )


def build_cache(input_path: Path, model_key: str) -> SentenceCache:
    """One pass over the pipeline, extracting the anchor token of every sentence."""
    root = input_path.parent
    indices: list[np.ndarray] = []
    values: list[np.ndarray] = []
    lengths: list[int] = []
    targets: list[bool] = []
    splits: list[str] = []
    traits: list[dict] = []
    n_layers = n_features = 0
    skipped = 0

    records = tqdm(
        iter_jsonl(input_path),
        total=line_len(input_path),
        desc="Sentence cache",
        unit="record",
    )
    with torch.inference_mode():
        for example in records:
            response = example["responses"][model_key]
            sentences = [
                (position, entry)
                for position, entry in enumerate(response["sentence_data"])
                if entry["target"] is not None
            ]
            if not sentences:
                continue

            annotation = response["annotate_tokens"]
            offsets = annotation["token_offsets"]
            text_length = len(annotation["generated_text"])

            features = torch.load(
                root / response["transcoder_features"],
                map_location="cpu",
                weights_only=True,
            ).coalesce()
            n_layers, n_positions, n_features = features.shape
            layer_ids, token_positions, feature_ids = features.indices()
            activations = features.values()
            # The activation tensor covers prompt + generation; token_labels
            # covers the generation alone, so this is where the two line up.
            generated_start = n_positions - len(annotation["token_labels"])

            for sentence_index, entry in sentences:
                token = anchor_index(offsets, min(len(entry["cum_sentence"]), text_length))
                if token is None:
                    skipped += 1
                    continue
                position = generated_start + token
                if not 0 <= position < n_positions:
                    skipped += 1
                    continue

                here = token_positions == position
                flat = (layer_ids[here] * n_features + feature_ids[here]).to(torch.int32)
                indices.append(flat.numpy())
                values.append(activations[here].float().numpy())
                lengths.append(int(here.sum()))

                targets.append(bool(entry["target"]))
                splits.append(example["split"])
                traits.append(
                    {
                        **{key: example.get(key) for key in TRAIT_KEYS},
                        "target": bool(entry["target"]),
                    }
                )
            del features

    if skipped:
        print(f"skipped {skipped} sentences whose anchor token could not be located")

    boundaries = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.asarray(lengths, dtype=np.int64), out=boundaries[1:])
    return SentenceCache(
        indices=np.concatenate(indices) if indices else np.empty(0, np.int32),
        values=np.concatenate(values).astype(np.float32)
        if values
        else np.empty(0, np.float32),
        offsets=boundaries,
        target=np.asarray(targets, dtype=bool),
        split=splits,
        traits=traits,
        n_layers=n_layers,
        n_features=n_features,
    )


def presence_counts(cache: SentenceCache, mask: np.ndarray) -> np.ndarray:
    """How many of the selected sentences each feature fires in."""
    rows = np.flatnonzero(mask)
    take = np.concatenate(
        [np.arange(cache.offsets[i], cache.offsets[i + 1]) for i in rows]
    ) if len(rows) else np.empty(0, dtype=np.int64)
    return np.bincount(cache.indices[take].astype(np.int64), minlength=cache.width)


def screen(
    cache: SentenceCache,
    train_mask: np.ndarray,
    labels: np.ndarray,
    top_k: int,
    min_presence: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Rank features by a two-proportion test on their firing rate.

    Uses the training rows and whatever labels are passed in, so the shuffled-label
    control screens on its own shuffled labels. Columns firing in fewer than
    min_presence training sentences are not tested.
    """
    positive = train_mask & labels
    negative = train_mask & ~labels
    n_positive, n_negative = int(positive.sum()), int(negative.sum())
    if n_positive == 0 or n_negative == 0:
        raise ValueError(
            "screening needs both classes in the training split; got "
            f"{n_positive} hallucinated and {n_negative} grounded training "
            "sentences (cat_left_out may have removed one class entirely)"
        )

    fired_positive = presence_counts(cache, positive).astype(np.float64)
    fired_negative = presence_counts(cache, negative).astype(np.float64)

    rate_positive = fired_positive / n_positive
    rate_negative = fired_negative / n_negative
    pooled = (fired_positive + fired_negative) / (n_positive + n_negative)
    standard_error = np.sqrt(
        pooled * (1 - pooled) * (1 / n_positive + 1 / n_negative)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(standard_error > 0, (rate_positive - rate_negative) / standard_error, 0.0)

    testable = (fired_positive + fired_negative) >= min_presence
    z = np.where(testable, z, 0.0)

    order = np.argsort(-np.abs(z))[:top_k]
    selected = np.sort(order[np.abs(z[order]) > 0])
    return selected, z, int(testable.sum())


def dense_block(cache: SentenceCache, selected: np.ndarray) -> np.ndarray:
    """Materialise the selected feature columns for every sentence."""
    lookup = np.full(cache.width, -1, dtype=np.int64)
    lookup[selected] = np.arange(len(selected))
    out = np.zeros((cache.n_sentences, len(selected)), dtype=np.float32)
    for row in range(cache.n_sentences):
        start, stop = cache.offsets[row], cache.offsets[row + 1]
        column = lookup[cache.indices[start:stop].astype(np.int64)]
        hit = column >= 0
        out[row, column[hit]] = cache.values[start:stop][hit]
    return out
