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
from types import SimpleNamespace

import yaml

from Scripts.common.config import REPO_ROOT, Config, config_from_cli, expand_env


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
    def verify_input(self) -> Path:
        return self.root / "verify-input-full.jsonl"

    @property
    def token_annotations(self) -> Path:
        return self.step_dir("03_annotate_tokens") / "token-annotations.jsonl"

    @property
    def target_grounded(self) -> Path:
        """Grounded examples matched to a hallucinated example's token position and type."""
        return self.step_dir("03a_target_grounded") / "target-grounded.jsonl"

    @property
    def baseline_clf(self) -> Path:
        return self.step_dir("04_baseline_clf") / "baseline-results.jsonl"

    @property
    def transcoder_features(self) -> Path:
        return self.step_dir("05_forward") / "transcoder-features.jsonl"

    @property
    def sparse_clf(self) -> Path:
        return self.step_dir("05a_sparse_clf", create=True) / "sparse-results.jsonl"

    @property
    def sparse_clf_cache(self) -> Path:
        # The sentence-indexed activation cache the classifier trains from; built
        # once from the 05_forward tensors, then reused by every run.
        return self.step_dir("05a_sparse_clf", create=True) / "sentence-cache.pt"

    @property
    def transcoder_features_dir(self) -> Path:
        # Directory artifact: the per-example .pt files the JSONL points at.
        return self.step_dir("05_forward", create=True) / "features"

    @property
    def tree_dir(self) -> Path:
        """Directory for the fitted tree, rules, metrics, and feature metadata."""
        return self.step_dir("05b_trace_tree", create=True)

    @property
    def tree_cache(self) -> Path:
        """Cached prompt-level activations consumed by the decision tree."""
        return self.tree_dir / "prompts.pt"

    @property
    def tree_rules(self) -> Path:
        """Directory of the re-fitted decision rules, one JSON per arm."""
        return self.tree_dir / "rules"

    @property
    def tree_labels(self) -> Path:
        """Feature descriptions keyed by feature name, used to label the tree figures."""
        return self.tree_dir / "feature-labels.json"

    @property
    def tree_figures(self) -> Path:
        """Directory of the TikZ tree figures."""
        return self.tree_dir / "tikz"

    @property
    def category_control(self) -> Path:
        """Summary of the category-only control for the trees."""
        return self.tree_dir / "category-control-summary.json"

    @property
    def hallucination_features(self) -> Path:
        return self.step_dir("05_forward") / "hallucination-features.pt"

    @property
    def stage2_recurrence(self) -> Path:
        # Graph-level follow-up to the Stage 1 screens; graphs land in a
        # "graphs" folder beside this index.
        return self.step_dir("06_circuit_trace", create=True) / "stage2-recurrence.jsonl"

    @property
    def attribution_dir(self) -> Path:
        # A directory artifact rather than a file, so it is created eagerly:
        # circuit-tracer writes into it directly.
        return self.step_dir("06_circuit_trace", create=True)

    def attribution_example_dir(self, user_prompt_index: int, answerable: bool) -> Path:
        """Per-example attribution folder, e.g. 06_circuit_trace/1237-answerable."""
        suffix = "answerable" if answerable else "unanswerable"
        path = self.attribution_dir / f"{user_prompt_index}-{suffix}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def matched_selection(self) -> Path:
        """The graphs the analyses read: one row per graph of the matched design."""
        return self.attribution_dir / "matched-selection.jsonl"

    @property
    def matched_graphs(self) -> Path:
        """One <index>-<answerable> folder per graph of the matched design."""
        return self.attribution_dir / "matched"

    @property
    def graph_candidates(self) -> Path:
        """Test-split responses the graphs may be built on, with their target slot."""
        return self.attribution_dir / "graph-prompt-candidates.jsonl"

    @property
    def graph_holdout(self) -> Path:
        """Input: (user_prompt_index, answerable) pairs excluded from the matched design."""
        return self.attribution_dir / "holdout-ids.csv"

    @property
    def matched_rule(self) -> Path:
        """The parameters and pool sizes the matched selection was made with."""
        return self.attribution_dir / "matched-selection-rule.json"

    @property
    def graph_metrics(self) -> Path:
        """Per-graph metrics read back from the graph.pt files."""
        return self.attribution_dir / "graph-metrics.jsonl"

    @property
    def graph_stats(self) -> Path:
        """Group statistics of the attribution shares over the matched graphs."""
        return self.attribution_dir / "graph-stats.json"

    @property
    def mass_convergence(self) -> Path:
        """Cumulative feature influence of the listed graphs."""
        return self.attribution_dir / "mass-convergence.json"

    @property
    def features_of_interest(self) -> Path:
        """Features selected often enough across the tree arms."""
        return self.attribution_dir / "features-of-interest.json"

    @property
    def foi_presence(self) -> Path:
        """Presence of each feature of interest in each matched graph."""
        return self.attribution_dir / "foi-presence.jsonl"

    @property
    def foi_stats(self) -> Path:
        """Presence difference of each feature of interest, hallucinated vs grounded."""
        return self.attribution_dir / "foi-stats.json"

    @property
    def foi_edges(self) -> Path:
        """Edges of the features of interest among the top aggregated edges of each graph."""
        return self.attribution_dir / "foi-edges.json"

    @property
    def human_annotations(self) -> Path:
        return self.step_dir("benchmark") / "human-annotations.jsonl"

    @property
    def trial_input(self) -> Path:
        return self.root / "claude_opus5_trial_input.jsonl"

    @property
    def opus_results(self) -> Path:
        return self.root / "claude_opus5_trial_results.jsonl"

    @property
    def chatgpt_results(self) -> Path:
        return self.step_dir("benchmark") / "chatgpt-taxonomy-results.jsonl"

    @property
    def fable_results(self) -> Path:
        return self.step_dir("benchmark") / "fable-taxonomy-results.jsonl"

    @property
    def response_lengths(self) -> Path:
        return self.root / "analysis" / "response-lengths.csv"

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


def resolve_paths(layout: RunLayout, section: Config, **defaults: Path) -> SimpleNamespace:
    """Resolve a step's configured path overrides against the run layout.

    Every step opens the same way: read `<step>.<name>_path` from the config and
    fall back to the layout when it is null. Spelling that out per path is three
    near-identical lines per step and the place a copy-pasted step silently reads
    the wrong artifact.

        paths = resolve_paths(
            layout, cfg.verify,
            pipeline_path=layout.generated,
            output_path=layout.verified(model, taxonomy.NAME, taxonomy.VERSION),
        )
        paths.pipeline_path

    A name that the section does not define raises out of Config, naming the key
    and the file, so a renamed setting fails loudly instead of falling back.
    """
    return SimpleNamespace(
        **{
            name: layout.pick(getattr(section, name), default)
            for name, default in defaults.items()
        }
    )


def load_step(step_file: str, description: str | None = None) -> tuple[Config, Config, RunLayout]:
    """Open a pipeline step: its config, its own section, and its run layout.

    Every step starts with the same line, and the section it reads is the one
    named after the file - Scripts/verify.py reads `verify:`, TraceRAG/forward.py
    reads `forward:`. Deriving the name instead of writing it out is what keeps
    the two from drifting apart, which is how `tree_config:` and `baseline_clf:`
    ended up not matching the steps that read them.

        cfg, step, layout = load_step(__file__, __doc__)
        paths = resolve_paths(
            layout, step,
            pipeline_path=layout.generated,
            output_path=layout.verified(...),
        )
    """
    cfg = config_from_cli(description)
    name = Path(step_file).stem
    try:
        section = getattr(cfg, name)
    except AttributeError as error:
        raise SystemExit(
            f"No '{name}:' section in {cfg.source_config}. Every step reads the "
            f"section named after its file, so Scripts/.../{name}.py needs one.\n"
            f"  {error}"
        ) from None
    if not isinstance(section, Config):
        raise SystemExit(f"'{name}:' in {cfg.source_config} must be a mapping of settings.")
    return cfg, section, RunLayout(cfg)
