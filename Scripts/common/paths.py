"""Where each step reads and writes.

Every artifact of a run lives under one folder named after the run, so a step
never has to reconstruct where a sibling step put its output:

    <output_root>/<run_name>/
        config.yaml                       the exact config that produced this run
        01_generate/records-<dataset>-<split>-<model>.jsonl
                                          records incl. necessary_chunk
        02_verify/verified-<verifier>-<prompt_version>.jsonl
        03_annotate_tokens/token-annotations.jsonl
        04_circuit_trace/<example>/        graph files per attributed example
        05_internal_states/internal-states-<model>.npz
                                          CEV/IAV per sentence, plus a
                                          row-aligned -sentences.jsonl sidecar
        06_classifier/results.json        classifier metrics per feature set
        benchmark/human-annotations.jsonl
        benchmark/score-judge.json
        logs/                              Slurm .dat files

<output_root> is $WORK/thesisOutput on Palma and ./output locally - see
resolve_output_root. Two filenames still carry identity rather than relying on
the folder: generation names dataset, split and model, and verification names
the verifier model and prompt version. Both are appended to across runs, so a
shared name would silently mix records that were produced differently.

A step should offer the layout path as the default and let the config override
it, which is what `pick` is for:

    layout = RunLayout(cfg)
    pipeline_path = layout.pick(cfg.verify.pipeline_path, layout.generated)
    output_path = layout.pick(
        cfg.verify.output_path, layout.verified(model, taxonomy.NAME, taxonomy.VERSION)
    )
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from Scripts.common.config import REPO_ROOT, Config, expand_env


def slugify(value: str) -> str:
    """Filesystem-safe fragment, e.g. 'gemini-3-flash-preview'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value.split("/")[-1]).strip("-")


def to_path(value: str | Path | None) -> Path | None:
    """A config value as a Path: env-expanded, relative to the repo root.

    Resolving against the repo rather than the working directory is what lets
    the same config behave identically in a laptop shell and a Slurm job, which
    starts wherever the scheduler happens to put it.
    """
    if value is None:
        return None
    path = value if isinstance(value, Path) else Path(expand_env(str(value))).expanduser()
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
    return to_path(root)


class RunLayout:
    """Resolves the paths of one run."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.root = resolve_output_root(cfg) / cfg.run_name

    # --- building blocks ---------------------------------------------------

    def step_dir(self, name: str, create: bool = False) -> Path:
        """Path of a step folder. Does not create it: asking where a file lives
        should not leave an empty directory behind when the file is only read.
        `io.write_jsonl` creates the parent when it actually writes."""
        path = self.root / name
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def pick(self, explicit: str | Path | None, default: Path) -> Path:
        """The configured path if one was set, otherwise the layout default.

        Takes the raw config value, so a step reads
        `layout.pick(cfg.verify.pipeline_path, layout.generated)` and gets a
        Path either way; relative settings resolve against the repo root.
        """
        return to_path(explicit) if explicit is not None else default

    # --- artifacts ---------------------------------------------------------

    @property
    def config_snapshot(self) -> Path:
        return self.root / "config.yaml"

    @property
    def generated(self) -> Path:
        """Step 1 output: one record per dataset example, with generated_text
        and the necessary_chunk that step 2 grounds against.

        Named after the three things that decide what is in it - dataset, split
        and generating model - so a folder holding several generations says
        which is which, and a run that switches model cannot append into the
        previous model's file the way a bare records.jsonl would.
        """
        stem = "-".join(
            (
                slugify(self.cfg.dataset.name),
                slugify(self.cfg.dataset.split),
                slugify(self.cfg.model.name),
                slugify(str(self.cfg.generate.max_new_tokens ))
            )
        )
        return self.step_dir("01_generate") / f"records-{stem}.jsonl"

    def verified(self, model: str, taxonomy: str, prompt_version: str) -> Path:
        """Step 2 output, named after the judge that produced it.

        All three are passed in rather than read from the config. The taxonomy
        and its version live next to the verifier logic they describe, and the
        model is whatever the verifier actually resolved verify.model to - the
        layout should name the file after the judge that ran, not re-derive its
        own guess.

        The taxonomy stays in the name even though only one is implemented: it
        is what existing output on disk is called, and a definition of
        "hallucinated" is a measurement of a particular thing. Should a second
        one ever be added, a shared filename would let resume merge them and the
        resulting file would describe a judge that never existed.
        """
        verifier = slugify(model)
        return (
            self.step_dir("02_verify")
            / f"verified-{verifier}-{slugify(taxonomy)}-{prompt_version}.jsonl"
        )

    @property
    def token_annotations(self) -> Path:
        return self.step_dir("03_annotate_tokens") / "token-annotations.jsonl"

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

    @property
    def internal_states(self) -> Path:
        """Step 5 output: one CEV/IAV row per sentence of every annotated response.

        Named after the model for the same reason `generated` is: the vectors
        are the internal states of one particular network, and a shared filename
        would let a second model's states be read as if they were the first's.
        """
        return (
            self.step_dir("05_internal_states")
            / f"internal-states-{slugify(self.cfg.model.name)}.npz"
        )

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
        snapshot = dict(self.cfg.to_dict())
        snapshot["_source_config"] = str(self.cfg.source_config or "")
        with self.config_snapshot.open("w", encoding="utf-8") as f:
            yaml.safe_dump(snapshot, f, sort_keys=False, allow_unicode=True)
        return self.config_snapshot
