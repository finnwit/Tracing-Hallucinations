"""Matched selection of the attribution graphs: hallucinated/grounded pairs per stratum.

    python Scripts/TraceRAG/select_matched_graphs.py --config configs/palma.yaml

Reads the candidates of select_graph_prompts. Holdout pairs are dropped first, then only
candidates whose target sits at `require_token_index` are kept. Within each answerability
stratum the hallucinated candidates are ranked by how far their response length is from the
cell median, and each takes the best unused grounded candidate (category, prompt length in
10-token buckets, position in the response, response length). No random numbers are drawn.
Also writes one config per graph next to the others in `config_dir`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from Scripts.common.config import REPO_ROOT, Config
from Scripts.common.io import iter_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths

STRATA = ("answerable", "unanswerable")
# Sort bucket for the prompt length difference, not a limit on it.
LENGTH_BUCKET = 10

CONFIG_TEMPLATE = """\
# TIME=01:00:00 MEM=128G ./Scripts/Palma/submit.sh circuit_tracing configs/{name}
extends: trace-params.yaml

circuit_tracing:
  user_prompt_index: {index}
  answerable: {answerable}
  target_token_offset: {offset}
  output_path: {output_path}
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        raise ValueError("no values")
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def load_categories(target_grounded_path: Path) -> dict[tuple[int, bool], str]:
    """RAGognize category of each (user_prompt_index, answerable)."""
    categories: dict[tuple[int, bool], str] = {}
    for record in iter_jsonl(target_grounded_path):
        key = (int(record["user_prompt_index"]), bool(record["answerable"]))
        categories[key] = str(record.get("category") or "UNKNOWN")
    return categories


def posfrac(candidate: dict) -> float:
    return int(candidate["target_token_index"]) / max(int(candidate["response_tokens"]), 1)


def match_key(grounded: dict, hallucinated: dict) -> tuple:
    """Distance of a grounded candidate from a hallucinated one; the smallest tuple wins."""
    return (
        0 if grounded["category"] == hallucinated["category"] else 1,
        abs(int(grounded["prompt_tokens"]) - int(hallucinated["prompt_tokens"])) // LENGTH_BUCKET,
        round(abs(posfrac(grounded) - posfrac(hallucinated)), 2),
        abs(int(grounded["response_tokens"]) - int(hallucinated["response_tokens"])),
        int(grounded["user_prompt_index"]),
    )


def select(candidates: list[dict], per_cell: int) -> tuple[list[dict], dict]:
    """Returns the chosen rows and per-stratum diagnostics."""
    chosen: list[dict] = []
    diagnostics: dict[str, dict] = {}
    for stratum in STRATA:
        hallucinated = [c for c in candidates
                        if c["stratum"] == stratum and c["label"] == "hallucinated"]
        grounded = [c for c in candidates
                    if c["stratum"] == stratum and c["label"] == "grounded"]
        diagnostics[stratum] = {
            "hallucinated_pool": len(hallucinated),
            "grounded_pool": len(grounded),
            "requested_per_cell": per_cell,
        }
        if not hallucinated or not grounded:
            diagnostics[stratum]["achieved_per_cell"] = 0
            continue

        cell_median = median([float(c["response_tokens"]) for c in hallucinated])
        hallucinated.sort(key=lambda c: (abs(c["response_tokens"] - cell_median),
                                         int(c["user_prompt_index"])))
        k = min(per_cell, len(hallucinated), len(grounded))
        diagnostics[stratum]["achieved_per_cell"] = k
        diagnostics[stratum]["hallucinated_median_response_tokens"] = cell_median

        available = list(grounded)
        for rank, h in enumerate(hallucinated[:k]):
            partner = min(available, key=lambda g: match_key(g, h))
            available.remove(partner)
            for member, pair_role in ((h, "hallucinated"), (partner, "grounded")):
                row = dict(member)
                row["pair_rank"] = rank
                row["pair_role"] = pair_role
                row["pair_id"] = f"{stratum}-{rank:02d}"
                row["cell_median_response_tokens"] = cell_median
                chosen.append(row)
            diagnostics[stratum].setdefault("pairs", []).append({
                "pair_id": f"{stratum}-{rank:02d}",
                "hallucinated": h["user_prompt_index"],
                "grounded": partner["user_prompt_index"],
                "category_match": h["category"] == partner["category"],
                "category": [h["category"], partner["category"]],
                "prompt_tokens": [h["prompt_tokens"], partner["prompt_tokens"]],
                "response_tokens": [h["response_tokens"], partner["response_tokens"]],
                "posfrac": [round(posfrac(h), 4), round(posfrac(partner), 4)],
            })
    return chosen, diagnostics


def target_offset(candidate: dict) -> int:
    """`circuit_tracing.target_token_offset`, checked against the stored value."""
    offset = int(candidate["target_token_index"]) - int(candidate["offset_zero_token_index"])
    if offset != int(candidate["target_token_offset"]):
        raise SystemExit(
            f"candidate {candidate['user_prompt_index']}-{candidate['stratum']}: stored "
            f"target_token_offset {candidate['target_token_offset']} disagrees with "
            f"target_token_index - offset_zero_token_index = {offset}"
        )
    return offset


def config_name(candidate: dict) -> str:
    return (f"trace-matched-{candidate['label']}-{candidate['stratum']}-"
            f"{candidate['user_prompt_index']}.yaml")


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.graph_candidates,
        target_grounded_path=layout.target_grounded,
        holdout_path=layout.graph_holdout,
        output_path=layout.matched_selection,
        rule_path=layout.matched_rule,
        config_dir=REPO_ROOT / "configs",
    )

    print(f"run:      {cfg.run_name}")
    print(f"root:     {layout.root}")
    print(f"config:   {cfg.source_config}")
    print(f"in:       {paths.pipeline_path}")
    print(f"category: {paths.target_grounded_path}")
    print(f"holdout:  {paths.holdout_path}")
    print(f"out:      {paths.output_path}")
    print(f"rule:     {paths.rule_path}")
    print(f"configs:  {paths.config_dir}")

    layout.snapshot_config()

    categories = load_categories(paths.target_grounded_path)

    candidates = []
    for row in iter_jsonl(paths.pipeline_path):
        row.pop("seeds_by_token_index", None)
        row["category"] = categories.get(
            (int(row["user_prompt_index"]), bool(row["answerable"])), "UNKNOWN")
        candidates.append(row)
    print(f"pool: {len(candidates)} candidates")

    # The holdout is a list of (user_prompt_index, answerable) pairs. Removing them before the
    # matching lets a removed member's partner search pick another candidate.
    holdout: set[tuple[int, bool]] = set()
    with paths.holdout_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            holdout.add((int(row["user_prompt_index"]),
                         str(row["answerable"]).strip().lower() == "true"))
    before = len(candidates)
    candidates = [c for c in candidates
                  if (int(c["user_prompt_index"]), bool(c["answerable"])) not in holdout]
    print(f"holdout: {len(holdout)} pairs -> {len(candidates)} of {before} remain")

    # Hallucinated members must have the target at this response token; -1 disables the filter.
    if step.require_token_index >= 0:
        before = len(candidates)
        candidates = [c for c in candidates
                      if int(c["target_token_index"]) == step.require_token_index]
        print(f"token index {step.require_token_index}: "
              f"{len(candidates)} of {before} remain")

    chosen, diagnostics = select(candidates, step.per_cell)
    for stratum in STRATA:
        d = diagnostics[stratum]
        print(f"  {stratum:<13} hallucinated {d['hallucinated_pool']:>4} / grounded "
              f"{d['grounded_pool']:>4} -> {d.get('achieved_per_cell', 0)} matched pairs")
        for pair in d.get("pairs", []):
            print(f"    {pair['pair_id']} h={pair['hallucinated']:>5} g={pair['grounded']:>5} "
                  f"cat={'=' if pair['category_match'] else 'X'} {pair['category'][0]}/"
                  f"{pair['category'][1]} prompt={pair['prompt_tokens']} "
                  f"resp={pair['response_tokens']} posfrac={pair['posfrac']}")

    paths.output_path.parent.mkdir(parents=True, exist_ok=True)
    paths.rule_path.parent.mkdir(parents=True, exist_ok=True)
    paths.config_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    for candidate in chosen:
        spec = dict(candidate)
        spec["target_token_offset"] = target_offset(candidate)
        spec["config"] = config_name(candidate)
        spec["output_path"] = str(
            layout.matched_graphs / f"{spec['user_prompt_index']}-{spec['stratum']}")
        spec["graph_id"] = f"{spec['user_prompt_index']}-{spec['stratum']}"
        specs.append(spec)

    for spec in specs:
        text = CONFIG_TEMPLATE.format(
            name=spec["config"],
            index=spec["user_prompt_index"],
            answerable="true" if spec["answerable"] else "false",
            offset=spec["target_token_offset"],
            output_path=spec["output_path"],
        )
        (paths.config_dir / spec["config"]).write_text(text, encoding="utf-8")

    with paths.output_path.open("w", encoding="utf-8") as handle:
        for spec in specs:
            handle.write(json.dumps(spec) + "\n")

    paths.rule_path.write_text(json.dumps({
        "per_cell": step.per_cell,
        "require_token_index": step.require_token_index,
        "holdout_path": str(paths.holdout_path),
        "holdout_sha256": sha256(paths.holdout_path),
        "length_bucket_tokens": LENGTH_BUCKET,
        "inputs": {
            str(paths.pipeline_path): sha256(paths.pipeline_path),
            str(paths.target_grounded_path): sha256(paths.target_grounded_path),
        },
        "diagnostics": diagnostics,
    }, indent=1), encoding="utf-8")

    print(f"\n{len(specs)} graph configs -> {paths.config_dir}")
    print(f"selection -> {paths.output_path}")
    print(f"rule      -> {paths.rule_path}")


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
