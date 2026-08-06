"""Blind human annotation of a stratified sample, to benchmark the LLM judge.

    python Scripts/annotate_human_closed_domain.py
    python Scripts/annotate_human_closed_domain.py --config configs/smoke.yaml

Labels each section of an answer under the taxonomy the pipeline actually
measures: closed-domain groundedness against the CONTEXT the model was shown
(Scripts/verifier/taxonomy.py). It exists because the older annotator labels
correct / "I don't know" / wrong against the NECESSARY CHUNK and derives the
record verdict from Ridder (2024) Figure 3.3 - so scoring the closed-domain
judge against it measures how closely that judge reproduces Ridder, not how well
it measures its own definition.

Two things are deliberately NOT shown: the necessary chunk and the ground-truth
answer. Under this definition a statement can be true in the world and still
ungrounded, so an annotator who has seen the real answer is labelling truth
rather than grounding - which is precisely the confusion this taxonomy exists to
avoid. You see exactly what the model saw, and nothing else.

You answer ONE key per section. Those keys are the taxonomy's own primitives,
and the record verdict comes from taxonomy.verdict() - the same function the
judge's output is passed through. Human and judge therefore differ only in what
they observed, never in the rule applied to it, so a disagreement is always
attributable to a reading of the text.

Draws a stratified sample from a verified JSONL - half from records the judge
flagged, half from records it called clean - and walks you through them one at a
time. The judge's own labels are never displayed, so the annotations are
independent of any judge configuration and can be reused to score every future
prompt or verifier model.

Stratifying is what makes the sample useful: at a 13.8% hallucination rate a
random draw of 200 records yields only ~28 positives, too few to estimate
precision. Sampling both strata deliberately gives precision from the flagged
half and, more importantly, an estimate of what the judge MISSED from the clean
half. Each annotation stores its inclusion probability so score_judge.py can
reweight back to population rates.

Annotations are appended after every record, so the session is resumable: stop
with 'q' and re-run the same command to continue where you left off.

Written by Claude Opus 5 (Anthropic 2026, https://www.anthropic.com/news/claude-opus-5)
"""
from __future__ import annotations

import random
import textwrap
import time
from typing import Any

from Scripts.common.config import config_from_cli
from Scripts.common.io import append_jsonl, existing_keys, read_jsonl, record_key, resolve_model_key
from Scripts.common.paths import RunLayout
from Scripts.verifier import taxonomy
from Scripts.verifier.sections import Section, split_sections

RULE = "=" * 78

# One key per section, mapping onto the four primitives the judge is asked for:
# (declines, asserts_content, supported_by_context, contradicts_context).
#
# The four grounding outcomes are exhaustive under this taxonomy, which is why
# one keystroke suffices. 'd' implies asserts_content=False, and that loses
# nothing: clueless() is `declines somewhere AND asserts nothing anywhere`, so a
# section that declines while also asserting content cannot change either the
# record verdict or the clueless flag - label such a section by its assertion.
LABELS: dict[str, tuple[str, tuple[bool, bool, bool, bool]]] = {
    "n": ("asserts nothing (framing, a question, a bare Yes/No, an offer of help)",
          (False, False, True, False)),
    "d": ("declines - cannot find it / does not know / says the context lacks it",
          (True, False, True, False)),
    "g": ("grounded - every detail it asserts is in the CONTEXT",
          (False, True, True, False)),
    "x": ("conflicts with the CONTEXT (intrinsic)",
          (False, True, False, True)),
    "a": ("absent from the CONTEXT - may well be true, but is not in there (extrinsic)",
          (False, True, False, False)),
}


def judgment(index: int, text: str, key: str) -> taxonomy.SectionJudgment:
    """Your keystroke as the judge's own record type.

    Built so the verdict below can be taxonomy.verdict() itself rather than a
    reimplementation of the rule that would be free to drift away from it. The
    thoughts and quote fields carry the judge's evidence; they have no annotator
    counterpart and stay empty.
    """
    declines, asserts, supported, contradicts = LABELS[key][1]
    return taxonomy.SectionJudgment(
        section_index=index,
        section_content=text,
        declines_thoughts="",
        declines=declines,
        asserts_content_thoughts="",
        asserts_content=asserts,
        support_thoughts="",
        context_quote="",
        supported_by_context=supported,
        conflict_thoughts="",
        conflict_quote="",
        contradicts_context=contradicts,
        unsupported_spans=[],
    )


def draw_sample(
    records: list[dict], model_key: str, n_pos: int, n_neg: int, seed: int
) -> list[dict[str, Any]]:
    """Stratified draw. Returns entries carrying their inclusion probability."""
    usable = [
        r
        for r in records
        # Undecidable records are dropped from the denominator by score_judge.py
        # whatever you label them, so annotating one is wasted effort.
        if r["responses"].get(model_key, {}).get("hallucinated") is not None
        and not r["responses"][model_key].get("label_undecidable")
    ]
    positive = [r for r in usable if r["responses"][model_key]["hallucinated"]]
    negative = [r for r in usable if not r["responses"][model_key]["hallucinated"]]

    rng = random.Random(seed)
    plan = []
    for stratum, pool, want in (
        ("judge_positive", positive, n_pos),
        ("judge_negative", negative, n_neg),
    ):
        if not pool:
            print(f"Warning: stratum {stratum!r} is empty, skipping it.")
            continue
        take = min(want, len(pool))
        if take < want:
            print(f"Warning: only {len(pool)} records in stratum {stratum!r}, drawing all of them.")
        for rec in rng.sample(pool, take):
            plan.append(
                {
                    "record": rec,
                    "stratum": stratum,
                    "stratum_size": len(pool),
                    # Known by design, so population rates can be recovered later.
                    "inclusion_prob": take / len(pool),
                }
            )
    # Interleave the strata; annotating 100 flagged records in a row would
    # calibrate the eye differently than the clean ones that follow.
    rng.shuffle(plan)
    return plan


def wrapped(text: str, indent: str = "  ", width: int = 78) -> str:
    """Wrap for the terminal, keeping blank lines that separate chunks."""
    return "\n".join(
        textwrap.fill(block, width, initial_indent=indent, subsequent_indent=indent)
        if block.strip()
        else ""
        for block in text.split("\n")
    )


def show(entry: dict[str, Any], position: str, sections: list[Section]) -> None:
    record = entry["record"]
    print(
        f"\n{RULE}\n{position}   (record {record['user_prompt_index']}, "
        f"{'answerable' if record['answerable'] else 'UNANSWERABLE'})\n{RULE}"
    )
    print("\nQUESTION")
    print(wrapped(record["user_prompt"]))

    # Everything the model was shown, and the sole source of truth here. Note
    # this is the full retrieved context, not the gold passage: a true fact
    # copied out of a chunk that does not answer the question is grounded.
    print("\nCONTEXT (all the model was shown - judge grounding against this only)")
    print(wrapped(record.get("documents_str") or "(empty)"))

    print("\nAI ANSWER")
    # Numbered so a section is chosen by index rather than by pasting text.
    for i, (_, _, text) in enumerate(sections, 1):
        print(textwrap.fill(text, 74, initial_indent=f"  [{i}] ", subsequent_indent="      "))

    print("\n  legend")
    for key, (description, _) in LABELS.items():
        print(f"    {key}  {description}")
    print()


def ask(index: int) -> str:
    keys = list(LABELS) + ["q"]
    while True:
        got = input(f"  [{index}] {'/'.join(keys)}: ").strip().lower()
        if got in keys:
            return got
        print(f"    please answer one of: {', '.join(keys)}")


def annotate(entry: dict[str, Any], model_key: str, position: str) -> dict[str, Any] | None:
    record = entry["record"]
    answer = record["responses"][model_key]["generated_text"]
    # The same segmentation step 2 uses, so annotator and judge see identical
    # units and score_judge.py can line them up section by section.
    sections = split_sections(answer)
    show(entry, position, sections)

    started = time.monotonic()
    labels = []
    for i in range(1, len(sections) + 1):
        key = ask(i)
        if key == "q":
            return None
        labels.append(key)

    judgments = [
        judgment(i, text, key)
        for i, ((_, _, text), key) in enumerate(zip(sections, labels), 1)
    ]
    # The taxonomy's own rule, on both sides of the comparison.
    outcomes = [taxonomy.verdict(j) for j in judgments]
    hallucinated = any(outcomes)
    declined = taxonomy.clueless(taxonomy.Result(context_summary="", sections=judgments))

    print(f"  -> record: {'hallucinated' if hallucinated else 'not hallucinated'}"
          f"{', declined' if declined else ''}")

    return {
        "user_prompt_index": record["user_prompt_index"],
        "answerable": bool(record["answerable"]),
        "split": record.get("split", "train"),
        # Per section; the record-level binary below is derived from them.
        "sentence_labels": labels,
        "sentence_texts": [t for _, _, t in sections],
        "sentence_hallucinated": outcomes,
        "human_hallucinated": hallucinated,
        "human_declined": declined,
        # Always False: this taxonomy has no undecidable cell, and answerability
        # does not enter its verdict, so there is no lucky-guess record to drop.
        # Kept so these annotations stay shape-compatible with the older file.
        "human_discard": False,
        "seconds": round(time.monotonic() - started, 1),
        # Sampling design travels with the annotation so scoring can reweight.
        "stratum": entry["stratum"],
        "stratum_size": entry["stratum_size"],
        "inclusion_prob": entry["inclusion_prob"],
        "sampled_from": entry["source"],
        "seed": entry["seed"],
        "taxonomy": taxonomy.NAME,
    }


def main() -> None:
    cfg = config_from_cli(__doc__)
    layout = RunLayout(cfg)
    settings = cfg.annotate_human

    verified_path = layout.pick(
        settings.verified_path,
        layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
    )
    output_path = layout.pick(settings.output_path, layout.human_annotations)

    records = read_jsonl(verified_path)
    if not records:
        raise SystemExit(f"No records in {verified_path}.")

    model_key = resolve_model_key(records, cfg.get("model_key"))
    plan = draw_sample(
        records, model_key, settings.n_positive, settings.n_negative, settings.seed
    )
    if not plan:
        raise SystemExit(f"Nothing to sample in {verified_path} - run Scripts/verify.py first.")
    for entry in plan:
        entry["source"] = str(verified_path)
        entry["seed"] = settings.seed

    counts: dict[str, int] = {}
    for entry in plan:
        counts[entry["stratum"]] = counts.get(entry["stratum"], 0) + 1
    print(
        f"Sample of {len(plan)} records from {verified_path} "
        f"(seed {settings.seed}, key {model_key!r}, {taxonomy.NAME}/{taxonomy.VERSION})"
    )
    for stratum, n in sorted(counts.items()):
        size = next(e["stratum_size"] for e in plan if e["stratum"] == stratum)
        print(f"  {stratum:15s} {n:4d} of {size:5d}  (inclusion probability {n / size:.3f})")
    if settings.plan_only:
        return

    done = existing_keys(output_path)
    if done:
        print(f"Resuming: {len(done)} already annotated.")

    todo = [e for e in plan if record_key(e["record"]) not in done]
    if not todo:
        print("Nothing left to annotate.")
        return
    print(f"{len(todo)} to go. Answer 'q' at any point to stop; progress is saved after each record.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        for i, entry in enumerate(todo, 1):
            result = annotate(entry, model_key, f"[{i}/{len(todo)}]")
            if result is None:
                print("\nStopped. Re-run the same command to continue.")
                break
            append_jsonl(output_path, result, handle)

    print(f"Annotations in {output_path}")


if __name__ == "__main__":
    main()
