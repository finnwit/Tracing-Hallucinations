"""Canonical paths for pipeline artifacts.

Artifacts live below ``<output_root>/<run_name>``. A step uses the matching
layout property as its default and :meth:`RunLayout.pick` for an optional config
override. Artifact filenames include the identities that make appending or
resuming safe, such as the dataset split and model name.
"""

# Refactored by OpenAI Codex on 2026-08-15.
# OpenAI. (2026). Codex [AI coding agent]. https://developers.openai.com/codex

from __future__ import annotations

import re
from pathlib import Path

import yaml

from Scripts.common.config import REPO_ROOT, Config, expand_env


def slugify(value: str) -> str:
    """Return a filesystem-safe final component of a model or dataset name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value.split("/")[-1]).strip("-")


def to_path(value: str | Path | None) -> Path | None:
    """A config value as a Path: env-expanded, relative to the repo root.

    Resolving against the repo rather than the working directory is what lets
    the same config behave identically in a laptop shell and a Slurm job, which
    starts wherever the scheduler happens to put it.
    """
    if value is None:
        return None
    path = (
        value
        if isinstance(value, Path)
        else Path(expand_env(str(value))).expanduser()
    )
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_output_root(cfg: Config) -> Path:
    """Absolute output root, falling back when a variable was not set.

    On Palma $WORK is defined and everything lands in $WORK/thesisOutput. On a
    machine without it, expand_env leaves the literal "${WORK}" in the string,
    which is the signal to use paths.output_root_fallback instead of creating a
    directory with a dollar sign in its name.
    """
    root = cfg.paths.output_root
    if "${" in root:
        root = cfg.paths.output_root_fallback
    resolved = to_path(root)
    if resolved is None:  # Config requires a root; keeps the return type honest.
        raise ValueError("paths.output_root must not be null")
    return resolved


class RunLayout:
    """Resolve every artifact belonging to one configured run."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.root = resolve_output_root(cfg) / cfg.run_name

    # --- building blocks ---------------------------------------------------

    def step_dir(self, name: str, create: bool = False) -> Path:
        """Return a step directory, optionally creating it."""
        path = self.root / name
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def pick(self, explicit: str | Path | None, default: Path) -> Path:
        """Return a configured path override or the supplied default."""
        return to_path(explicit) if explicit is not None else default

    @property
    def dataset_split(self) -> str:
        """Name used for artifacts that contain the configured dataset split."""
        return self.cfg.dataset.split

    def _artifact(
        self,
        step: str,
        prefix: str,
        *identity: object,
        suffix: str = ".jsonl",
    ) -> Path:
        """Build an artifact filename from filesystem-safe identity parts."""
        parts = [prefix, *(slugify(str(part)) for part in identity)]
        return self.step_dir(step) / ("-".join(parts) + suffix)

    # --- artifacts ---------------------------------------------------------

    @property
    def config_snapshot(self) -> Path:
        return self.root / "config.yaml"

    @property
    def generated(self) -> Path:
        """Generated records, identified by data and generation settings."""
        return self._artifact(
            "01_generate",
            "records",
            self.cfg.dataset.name,
            self.dataset_split,
            self.cfg.model.name,
            self.cfg.model.max_new_tokens,
        )

    def verified(self, model: str, taxonomy: str, version: str) -> Path:
        """Verified records for a judge model and taxonomy version.

        One file holds every split; the `split` field on each record tells them
        apart, so the name does not carry a split of its own.
        """
        return self._artifact(
            "02_verify",
            "verified",
            self.dataset_split,
            model,
            taxonomy,
            version,
        )

    @property
    def token_annotations(self) -> Path:
        return self.step_dir("03_annotate_tokens") / "token-annotations.jsonl"

    @property
    def baseline_clf(self) -> Path:
        return self.step_dir("03b_baseline_clf") / "baseline-results.jsonl"

    @property
    def transcoder_features(self) -> Path:
        return self.step_dir("03c_forward") / "transcoder-features.jsonl"

    @property
    def transcoder_features_dir(self) -> Path:
        # Directory artifact: the per-example .pt files the JSONL points at.
        return self.step_dir("03c_forward", create=True) / "features"

    @property
    def tree_dir(self) -> Path:
        """Directory for the fitted tree, rules, metrics, and feature metadata."""
        return self.step_dir("03e_trace_tree", create=True)

    @property
    def tree_cache(self) -> Path:
        """Cached prompt-level activations consumed by the decision tree."""
        return self.tree_dir / "prompts.pt"

    @property
    def tensor_statistics(self) -> Path:
        return self.step_dir("03c_forward") / "tensor-statistics.pt"

    @property
    def attribution_dir(self) -> Path:
        # A directory artifact rather than a file, so it is created eagerly:
        # circuit-tracer writes into it directly.
        return self.step_dir("04_circuit_trace", create=True)

    def attribution_example_dir(self, user_prompt_index: int, answerable: bool) -> Path:
        """Per-example attribution folder, e.g. 04_circuit_trace/1237-answerable."""
        suffix = "answerable" if answerable else "unanswerable"
        path = self.attribution_dir / f"{user_prompt_index}-{suffix}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def sentence_index(states_path: Path) -> Path:
        """The row-aligned metadata sidecar of an internal-states file.

        Derived from the .npz rather than resolved separately so that pointing
        `internal_states.output_path` somewhere else moves both halves together;
        row i of every array in the .npz is line i of this file.
        """
        return states_path.with_name(states_path.stem + "-sentences.jsonl")

    @property
    def classifier_results(self) -> Path:
        return self.step_dir("06_classifier") / "results.json"

    @property
    def human_annotations(self) -> Path:
        return self.step_dir("benchmark") / "human-annotations.jsonl"

    @property
    def judge_report(self) -> Path:
        return self.step_dir("benchmark") / "score-judge.json"

    @property
    def logs(self) -> Path:
        return self.step_dir("logs", create=True)

    # --- provenance --------------------------------------------------------

    def snapshot_config(self) -> Path:
        """Write the merged config into the run folder and return its path.

        Call this at the start of a step that writes artifacts. Half a year
        later the folder still says which model, prompt version and thresholds
        produced what is in it. The source file is recorded alongside so the
        merged values can be traced back to the selected config.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        snapshot = self.cfg.to_dict()
        snapshot["_source_config"] = str(self.cfg.source_config or "")
        with self.config_snapshot.open("w", encoding="utf-8") as f:
            yaml.safe_dump(snapshot, f, sort_keys=False, allow_unicode=True)
        return self.config_snapshot
