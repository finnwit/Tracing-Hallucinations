"""Quick agreement check between a verified JSONL and the human annotations.

Fast feedback while iterating on a prompt - no bootstrap, no intervals. Use
score_judge.py for numbers that go in the thesis.

    python Scripts/compare_judge.py --verified output/benchmark/02_verify/verified-....jsonl
    python Scripts/compare_judge.py --verified ... --show 20

Counts are reported raw and reweighted by 1/inclusion_prob, because the sample
was drawn stratified: raw numbers describe the sample, weighted ones estimate
the population.
"""

from __future__ import annotations

import argparse
import textwrap
from collections import Counter
from pathlib import Path

from Scripts.common.io import read_jsonl, record_key, resolve_model_key

REPO_ROOT = Path(__file__).resolve().parents[1]

# Section labels either annotator can write, for the error breakdown below.
LABEL_LEGEND = {
    "n": "asserts nothing", "d": "declines", "g": "grounded",
    "x": "conflicts", "a": "absent",
    "c": "correct", "i": "idk", "w": "wrong",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verified", type=Path, required=True, help="Step-2 output.")
    p.add_argument(
        "--annotations",
        type=Path,
        default=REPO_ROOT.parent / "Tracing-Hallucination/output/human-annotations-v2.jsonl",
    )
    p.add_argument("--model-key", default=None)
    p.add_argument("--show", type=int, default=10, help="Disagreements to print.")
    return p.parse_args()


def ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def stats(pairs: list[tuple[bool, bool, float]]) -> dict[str, float]:
    tp = sum(w for j, h, w in pairs if j and h)
    fp = sum(w for j, h, w in pairs if j and not h)
    fn = sum(w for j, h, w in pairs if not j and h)
    tn = sum(w for j, h, w in pairs if not j and not h)
    total = tp + fp + fn + tn
    acc = ratio(tp + tn, total)
    pe = ratio((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), total**2)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision,
        "recall": recall,
        "F1": ratio(2 * precision * recall, precision + recall),
        "accuracy": acc,
        "kappa": ratio(acc - pe, 1 - pe),
    }


def report(name: str, pairs: list[tuple[bool, bool, float]]) -> None:
    if not pairs:
        print(f"\n{name}: nothing to compare")
        return
    raw = stats([(j, h, 1.0) for j, h, _ in pairs])
    weighted = stats(pairs)
    print(f"\n{name}  ({len(pairs)} records)")
    print(f"  {'':10s} {'raw':>10s} {'weighted':>10s}")
    for key in ("TP", "FP", "FN", "TN"):
        print(f"  {key:10s} {raw[key]:10.0f} {weighted[key]:10.0f}")
    for key in ("precision", "recall", "F1", "accuracy"):
        print(f"  {key:10s} {raw[key]:9.1%} {weighted[key]:9.1%}")
    print(f"  {'kappa':10s} {raw['kappa']:10.3f} {weighted['kappa']:10.3f}")


def main() -> None:
    args = parse_args()
    human = read_jsonl(args.annotations)
    verified = read_jsonl(args.verified)
    model_key = resolve_model_key(verified, args.model_key)
    by_key = {record_key(r): r for r in verified}

    print(f"annotations {args.annotations}  ({len(human)} records)")
    print(f"judge       {args.verified}")
    print(
        "\n  NOTE: human_hallucinated comes from Ridder's Figure 3.3, so this\n"
        "  scores how closely the closed-domain judge reproduces Ridder - not\n"
        "  how well it measures its own definition. Needs the context primitives.\n"
    )

    hallu: list[tuple[bool, bool, float]] = []
    sentences: list[tuple[bool, bool, float]] = []
    decline: list[tuple[bool, bool, float]] = []
    disagreements = []
    # Which human sentence labels the judge gets wrong. This is the cut that
    # localises over-flagging: false positives concentrated on 'i' means the
    # judge is mislabelling refusals, not misjudging facts.
    wrong_by_label = {"FP": Counter(), "FN": Counter()}
    skipped = {"missing": 0, "unverified": 0, "undecidable": 0, "unsure": 0, "unaligned": 0}

    for ann in human:
        record = by_key.get(record_key(ann))
        if record is None:
            skipped["missing"] += 1
            continue
        resp = record["responses"].get(model_key, {})
        weight = 1.0 / ann["inclusion_prob"]

        if resp.get("clueless") is not None:
            decline.append((bool(resp["clueless"]), ann["human_declined"], weight))

        if resp.get("hallucinated") is None:
            skipped["unverified"] += 1
            continue

        # Sentence level, directly comparable to Ridder's Table 3.7 (his
        # benchmark was 300 sentences, not records). Both sides segment with
        # split_sections, so the units line up unless the judge dropped one.
        judged = resp.get("sections") or []
        gold_sentences = ann["sentence_hallucinated"]
        if len(judged) != len(gold_sentences):
            skipped["unaligned"] += 1
        else:
            for section, gold, label in zip(
                judged, gold_sentences, ann["sentence_labels"]
            ):
                said = section.get("hallucinated")
                if said is None or gold is None or not section.get("usable", True):
                    continue
                sentences.append((bool(said), bool(gold), weight))
                if said != gold:
                    wrong_by_label["FP" if said else "FN"][label] += 1
        if resp.get("label_undecidable"):
            skipped["undecidable"] += 1
            continue
        if ann["human_hallucinated"] is None:
            skipped["unsure"] += 1
            continue

        judge = bool(resp["hallucinated"])
        gold = bool(ann["human_hallucinated"])
        hallu.append((judge, gold, weight))
        if judge != gold:
            disagreements.append((ann, resp))

    print(
        f"skipped: {skipped['missing']} not in judge file, "
        f"{skipped['unverified']} unverified, {skipped['undecidable']} undecidable, "
        f"{skipped['unsure']} unsure, {skipped['unaligned']} section-count mismatch"
    )
    report("hallucinated (record)", hallu)
    report("hallucinated (sentence)", sentences)
    report("declined  (judge field: clueless)", decline)

    if any(wrong_by_label.values()):
        # The alphabet depends on which annotator wrote the file: the
        # closed-domain one labels n/d/g/x/a, the older Ridder one c/i/w.
        legend = ", ".join(
            f"{k}={v}" for k, v in sorted(LABEL_LEGEND.items())
            if any(k in counts for counts in wrong_by_label.values())
        )
        print(f"\nsentence errors by human label  ({legend})")
        for kind in ("FP", "FN"):
            counts = wrong_by_label[kind]
            shown = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
            print(f"  {kind}: {shown}")
        # Refusals and framing assert nothing, so a judge that flags them is
        # failing the gate rather than misjudging grounding.
        refusals = sum(wrong_by_label["FP"].get(k, 0) for k in ("i", "d", "n"))
        if refusals > sum(wrong_by_label["FP"].values()) / 2:
            print("  -> most false positives assert nothing; check "
                  "asserts_content, not the grounding criteria")

    if not args.show or not disagreements:
        return
    print(f"\n{'=' * 78}\nDISAGREEMENTS ({len(disagreements)}, showing {args.show})")
    for ann, resp in disagreements[: args.show]:
        gold = "hallucinated" if ann["human_hallucinated"] else "clean"
        said = "hallucinated" if resp["hallucinated"] else "clean"
        print(f"\n{'-' * 78}")
        print(
            f"{ann['user_prompt_index']} "
            f"{'answerable' if ann['answerable'] else 'UNANSWERABLE'}  "
            f"human={gold}  judge={said}  [{ann['stratum']}]"
        )
        for label, text in zip(ann["sentence_labels"], ann["sentence_texts"]):
            print(textwrap.fill(text, 74, initial_indent=f"  [{label}] ",
                                subsequent_indent="      "))
        for span in resp.get("hallucination_spans") or []:
            print(f"  -> {span['reason']}: {span['text'][:90]!r}")
            print(textwrap.fill(span["explanation"], 74, initial_indent="     ",
                                subsequent_indent="     "))


if __name__ == "__main__":
    main()
