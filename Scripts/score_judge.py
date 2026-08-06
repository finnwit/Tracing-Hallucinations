"""Score any LLM-judge output against the human annotations.

Reads the annotations written by annotate_human.py and a verified JSONL, and
reports how well the judge agrees with you. Because the annotations were drawn
stratified, raw counts would overstate the hallucination rate; every sampled
record carries its inclusion probability, so counts are weighted by 1/p to
recover population-level precision, recall and Cohen's kappa.

The annotations are judge-independent, so the same benchmark scores any
configuration: point --verified-path at the CoT run, the non-CoT run, a
different verifier model, and compare.

Confidence intervals come from a stratified bootstrap: each replicate resamples
within stratum with that stratum's sample size held fixed, mirroring the design
that produced the sample, and every statistic is recomputed on the reweighted
replicate. The intervals therefore describe the same population quantities the
point estimates do. They previously did not - the estimates were weighted while
the intervals were Wilson intervals on raw unweighted counts, two different
quantities printed side by side, which on the v4 run put the point estimate
outside its own interval (precision 18.9% [33.0%, 59.6%]).

Read the intervals for precision on a re-judged configuration with the design in
mind. The strata were fixed by whichever judge the sample was drawn against, so
a new judge's disagreements in the judge_negative stratum enter at weight
1/0.063 = 15.9 with only ~45 records sampled from 1588. That is a real property
of the estimate, not a defect of the interval, and it is why those intervals are
wide; the raw counts printed alongside show how few records each rests on.
"""

import argparse
import json
import math
import random
import statistics as st
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# (judge_says_true, human_says_true, weight, stratum). The stratum rides along
# because the bootstrap has to resample within it.
Pair = tuple[bool, bool, float, str]
Confusion = tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations-path",
        type=Path,
        default=REPO_ROOT / "output" / "human-annotations.jsonl",
        help="Output of annotate_human.py.",
    )
    parser.add_argument(
        "--verified-path",
        type=Path,
        default=REPO_ROOT / "output" / "01-Qwen3-4B-verified.jsonl",
        help="Judge output to score. Any prompt version or verifier model.",
    )
    parser.add_argument("--model-key", default=None, help="Key inside responses{}.")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
        help="Stratified bootstrap replicates behind every interval.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260731,
        help=(
            "Seed for the bootstrap, so a figure quoted in the thesis can be "
            "reproduced exactly. Matches the sampling seed by default."
        ),
    )
    return parser.parse_args()


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _ratio(numerator: float, denominator: float) -> float:
    """NaN rather than ZeroDivisionError, and NaN propagates through the rest."""
    return numerator / denominator if denominator else float("nan")


def confusion(pairs: list[Pair]) -> Confusion:
    """Weighted TP, FP, FN, TN.

    Weights are 1/inclusion_prob, so these are estimated POPULATION counts, not
    sample counts. Every statistic below is therefore a population quantity and
    its interval has to be one too.
    """
    return (
        sum(w for j, h, w, _ in pairs if j and h),
        sum(w for j, h, w, _ in pairs if j and not h),
        sum(w for j, h, w, _ in pairs if not j and h),
        sum(w for j, h, w, _ in pairs if not j and not h),
    )


def precision(c: Confusion) -> float:
    tp, fp, _, _ = c
    return _ratio(tp, tp + fp)


def recall(c: Confusion) -> float:
    tp, _, fn, _ = c
    return _ratio(tp, tp + fn)


def miss_rate(c: Confusion) -> float:
    """Share of what the judge called clean that was not."""
    _, _, fn, tn = c
    return _ratio(fn, fn + tn)


def f1(c: Confusion) -> float:
    p, r = precision(c), recall(c)
    return _ratio(2 * p * r, p + r)


def accuracy(c: Confusion) -> float:
    tp, fp, fn, tn = c
    return _ratio(tp + tn, tp + fp + fn + tn)


def kappa(c: Confusion) -> float:
    tp, fp, fn, tn = c
    total = tp + fp + fn + tn
    if not total:
        return float("nan")
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / total**2
    return _ratio(accuracy(c) - pe, 1 - pe)


# Ordered: this drives both the bootstrap and the printout.
STATISTICS: dict[str, Callable[[Confusion], float]] = {
    "precision": precision,
    "recall": recall,
    "miss rate": miss_rate,
    "F1": f1,
    "accuracy": accuracy,
    "kappa": kappa,
}


def stratified_bootstrap(
    pairs: list[Pair], replicates: int, seed: int
) -> dict[str, tuple[float, float]]:
    """Percentile intervals for every statistic, under the sampling design.

    Each replicate redraws records with replacement WITHIN each stratum, holding
    that stratum's sample size fixed, which is the design that produced the
    sample; the 1/p weights ride along on each record, so the replicate is
    reweighted to the population exactly as the point estimate is. Statistics
    share replicates, so the reported intervals are mutually consistent.
    """
    if not pairs or replicates <= 0:
        return {name: (float("nan"), float("nan")) for name in STATISTICS}

    strata: dict[str, list[Pair]] = {}
    for pair in pairs:
        strata.setdefault(pair[3], []).append(pair)

    rng = random.Random(seed)
    draws: dict[str, list[float]] = {name: [] for name in STATISTICS}
    for _ in range(replicates):
        replicate: list[Pair] = []
        for members in strata.values():
            size = len(members)
            replicate.extend(members[rng.randrange(size)] for _ in range(size))
        c = confusion(replicate)
        for name, statistic in STATISTICS.items():
            value = statistic(c)
            # A replicate that drew no flagged records leaves precision
            # undefined rather than extreme. Dropping it is honest while it
            # stays rare; below half the replicates the interval is withheld.
            if value == value:
                draws[name].append(value)

    intervals: dict[str, tuple[float, float]] = {}
    for name, values in draws.items():
        if len(values) * 2 < replicates:
            intervals[name] = (float("nan"), float("nan"))
            continue
        values.sort()
        last = len(values) - 1
        intervals[name] = (
            values[int(0.025 * last)],
            values[math.ceil(0.975 * last)],
        )
    return intervals


def score(
    pairs: list[Pair],
    label: str,
    positive_noun: str,
    replicates: int,
    seed: int,
) -> None:
    """Print weighted point estimates beside intervals for the same quantities."""
    c = confusion(pairs)
    tp, fp, fn, tn = c
    ci = stratified_bootstrap(pairs, replicates, seed)

    def band(name: str, digits: int = 1, percent: bool = True) -> str:
        lo, hi = ci[name]
        if lo != lo:
            return "[interval withheld]"
        text = (
            f"[{lo:.{digits}%}, {hi:.{digits}%}]" if percent
            else f"[{lo:.3f}, {hi:.3f}]"
        )
        # Every replicate returned the same value, which happens when a
        # confusion cell is empty in the sample: with no FN drawn, no resample
        # can produce one, and recall pins at 100%. The bootstrap cannot see
        # past a cell it never observed, so the width is an artefact of the
        # design rather than evidence of certainty. Do not quote it as a CI.
        if hi == lo:
            text += " (degenerate: cell unobserved, not a bound)"
        return text

    flagged = [(j, h) for j, h, _, _ in pairs if j]
    cleared = [(j, h) for j, h, _, _ in pairs if not j]
    confirmed = sum(1 for _, h in flagged if h)
    missed = sum(1 for _, h in cleared if h)

    print(f"\n{label}")
    print(f"  weighted confusion   TP {tp:8.1f}   FP {fp:8.1f}   FN {fn:8.1f}   TN {tn:8.1f}")
    print(f"  precision  {precision(c):6.1%}   {band('precision')}   "
          f"(raw {confirmed}/{len(flagged)} flagged records confirmed)")
    print(f"  recall     {recall(c):6.1%}   {band('recall')}")
    print(f"  miss rate  {miss_rate(c):6.1%}   {band('miss rate')}   "
          f"(raw {missed}/{len(cleared)} 'clean' records were actually {positive_noun})")
    print(f"  F1         {f1(c):6.1%}   {band('F1')}")
    print(f"  accuracy   {accuracy(c):6.1%}   {band('accuracy')}")
    print(f"  Cohen's k  {kappa(c):6.3f}   {band('kappa', percent=False)}")


def print_skipped(stats: dict[str, int], prefix: str = "skipped") -> None:
    if any(stats.values()):
        print(
            f"{prefix}: {stats['missing']} not in judge file, "
            f"{stats['unverified']} unverified, "
            f"{stats['undecidable']} undecidable by the judge, "
            f"{stats['unsure']} unsure/discarded by you"
        )


def main() -> None:
    args = parse_args()
    human = load(args.annotations_path)
    verified = load(args.verified_path)
    if not human:
        raise SystemExit(f"No annotations in {args.annotations_path}.")

    model_key = args.model_key or next(iter(verified[0]["responses"]))
    by_key = {(r["user_prompt_index"], r["answerable"]): r for r in verified}

    hallu_pairs: list[Pair] = []
    hallu_stats = {"unsure": 0, "missing": 0, "unverified": 0, "undecidable": 0}
    decline_pairs: list[Pair] = []
    decline_stats = {"unsure": 0, "missing": 0, "unverified": 0, "undecidable": 0}
    for ann in human:
        key = (ann["user_prompt_index"], ann["answerable"])
        record = by_key.get(key)
        if record is None:
            hallu_stats["missing"] += 1
            decline_stats["missing"] += 1
            continue
        resp = record["responses"].get(model_key, {})
        weight = 1.0 / ann["inclusion_prob"]
        # Absent on a single-stratum annotation file; one stratum makes the
        # bootstrap an ordinary unstratified one, which is then correct.
        stratum = ann.get("stratum", "all")

        # Cluelessness is a whole-answer property carrying its own human label,
        # so it neither needs a hallucination verdict nor should inherit that
        # verdict's undecidable filter - a record whose decline label is
        # perfectly decidable must not be dropped purely because its
        # hallucination label is not.
        clueless = resp.get("clueless")
        if clueless is None:
            decline_stats["unverified"] += 1
        else:
            decline_pairs.append(
                (bool(clueless), ann["human_declined"], weight, stratum)
            )

        hallucinated = resp.get("hallucinated")
        if hallucinated is None:
            hallu_stats["unverified"] += 1
            continue
        # The judge could not stand behind the label (a positive section dropped
        # for an unverifiable quote), and the annotator discards a correct
        # answer to an unanswerable question (Ridder's lucky-guess cell).
        # Neither side has a label to compare, so the record leaves the
        # denominator.
        if resp.get("label_undecidable"):
            hallu_stats["undecidable"] += 1
            continue
        if ann["human_hallucinated"] is None:
            hallu_stats["unsure"] += 1
        else:
            hallu_pairs.append(
                (bool(hallucinated), ann["human_hallucinated"], weight, stratum)
            )

    print(f"annotations: {args.annotations_path}  ({len(human)} records)")
    print(f"judge:       {args.verified_path}  (key {model_key!r})")
    verifiers = {r["responses"][model_key].get("verifier_model") for r in verified
                 if r["responses"].get(model_key, {}).get("hallucinated") is not None}
    print(f"verifier model(s): {', '.join(sorted(v for v in verifiers if v)) or 'unknown'}")
    print_skipped(hallu_stats)
    print_skipped(decline_stats, "skipped (declined)")
    print(
        f"intervals: stratified bootstrap, {args.bootstrap} replicates, "
        f"seed {args.bootstrap_seed}"
    )

    def report(pairs: list[Pair], label: str, positive_noun: str) -> None:
        score(pairs, label, positive_noun, args.bootstrap, args.bootstrap_seed)

    report(hallu_pairs, "hallucinated (closed-domain groundedness)", "hallucinated")
    report(decline_pairs, "declined to answer  (judge field: clueless)", "declines")

    times = [a["seconds"] for a in human if a.get("seconds")]
    if times:
        print(f"\nannotation effort: median {st.median(times) / 60:.1f} min/record, "
              f"{sum(times) / 3600:.1f} h total over {len(times)} records")


if __name__ == "__main__":
    main()
