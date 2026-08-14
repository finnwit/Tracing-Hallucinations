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
from pathlib import Path

from Scripts.common.io import read_jsonl, record_key
from Scripts.common.utils import resolve_model_key

REPO_ROOT = Path(__file__).resolve().parents[1]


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
        "  scores how closely the RAGognize judge reproduces Ridder.\n"
    )

    hallu: list[tuple[bool, bool, float]] = []
    decline: list[tuple[bool, bool, float]] = []
    disagreements = []
    skipped = {"missing": 0, "unverified": 0, "unsure": 0}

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
        f"{skipped['unverified']} unverified, {skipped['unsure']} unsure"
    )
    report("hallucinated (record)", hallu)
    report("declined  (judge field: clueless)", decline)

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
