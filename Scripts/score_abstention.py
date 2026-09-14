"""Abstention against the hallucination verdict, per answerability stratum.

    python Scripts/score_abstention.py
    python Scripts/score_abstention.py --config configs/palma.yaml

The judge sets two response-level flags, `hallucinated` and `clueless` (the
response states that it lacks the information to answer). This crosses them
within each stratum and prints the LaTeX rates table. The unit is the response;
records without a verdict are excluded and counted, not treated as grounded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.verifier import taxonomy_ragognizer as taxonomy


def _ratio(numerator: float, denominator: float) -> float:
    """NaN instead of ZeroDivisionError."""
    return numerator / denominator if denominator else float("nan")


@dataclass(frozen=True)
class Cross:
    """clueless x hallucinated, on one stratum. Positive = hallucinated."""

    hall_abst: int = 0   # hallucinated and abstention-framed
    hall_plain: int = 0  # hallucinated, not abstention-framed
    grnd_abst: int = 0   # grounded and abstention-framed
    grnd_plain: int = 0  # grounded, not abstention-framed

    @property
    def n(self) -> int:
        return self.hall_abst + self.hall_plain + self.grnd_abst + self.grnd_plain

    @property
    def hallucinated(self) -> int:
        return self.hall_abst + self.hall_plain

    @property
    def grounded(self) -> int:
        return self.grnd_abst + self.grnd_plain

    @property
    def abstained(self) -> int:
        return self.hall_abst + self.grnd_abst

    @property
    def prevalence(self) -> float:
        return _ratio(self.hallucinated, self.n)

    @property
    def abstention_rate(self) -> float:
        return _ratio(self.abstained, self.n)

    @property
    def abstention_given_grounded(self) -> float:
        return _ratio(self.grnd_abst, self.grounded)

    @property
    def abstention_given_hallucinated(self) -> float:
        return _ratio(self.hall_abst, self.hallucinated)

    @property
    def precision_abstention_as_hallucination(self) -> float:
        """Flag every abstention: how often is it a hallucination?"""
        return _ratio(self.hall_abst, self.abstained)

    @property
    def lift_abstention_as_hallucination(self) -> float:
        return _ratio(self.precision_abstention_as_hallucination, self.prevalence)

    @property
    def kappa_abstention_grounded(self) -> float:
        """Cohen's kappa between `clueless` and `grounded`, both set by the same judge."""
        n = self.n
        if not n:
            return float("nan")
        # Rater A = abstention, Rater B = grounded.
        observed = _ratio(self.grnd_abst + self.hall_plain, n)
        p_abst = _ratio(self.abstained, n)
        p_grnd = _ratio(self.grounded, n)
        expected = p_abst * p_grnd + (1 - p_abst) * (1 - p_grnd)
        return _ratio(observed - expected, 1 - expected)


def cross_of(records: list[dict], model_key: str) -> tuple[Cross, int]:
    """One stratum's cross table, plus the number of records without a verdict."""
    hall_abst = hall_plain = grnd_abst = grnd_plain = 0
    unverified = 0
    for record in records:
        response = record.get("responses", {}).get(model_key)
        if response is None:
            continue
        hallucinated = response.get("hallucinated")
        if hallucinated is None:
            unverified += 1
            continue
        if "clueless" not in response:
            raise SystemExit(
                f"record {record.get('user_prompt_index')} "
                f"(answerable={record.get('answerable')}) has a verdict but no "
                "`clueless` field; re-run verify.py"
            )
        clueless = bool(response["clueless"])
        if hallucinated:
            hall_abst, hall_plain = (hall_abst + 1, hall_plain) if clueless else (hall_abst, hall_plain + 1)
        else:
            grnd_abst, grnd_plain = (grnd_abst + 1, grnd_plain) if clueless else (grnd_abst, grnd_plain + 1)
    return Cross(hall_abst, hall_plain, grnd_abst, grnd_plain), unverified


def _pct(value: float) -> str:
    return "---" if math.isnan(value) else f"{100 * value:.1f}\\%"


def _num(value: float, digits: int = 2) -> str:
    return "---" if math.isnan(value) else f"{value:.{digits}f}"


def rates_table(strata: dict[str, Cross]) -> str:
    rows = []
    for name, cross in strata.items():
        rows.append(
            f"    {name} & ${cross.n}$ & {_pct(cross.prevalence)} & "
            f"{_pct(cross.abstention_rate)} & {_pct(cross.abstention_given_grounded)} & "
            f"{_pct(cross.abstention_given_hallucinated)} & "
            f"{_num(cross.kappa_abstention_grounded)} & "
            f"{_pct(cross.precision_abstention_as_hallucination)} & "
            f"${_num(cross.lift_abstention_as_hallucination)}\\times$ \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table}}[!htbp]
  \\centering\\small
  \\setlength{{\\tabcolsep}}{{4pt}}
  \\begin{{tabularx}}{{\\textwidth}}{{Xrrrrrrrr}}
    \\toprule
    Stratum & $n$ & Halluc. & Abst. & Abst.\\,$\\mid$\\,G & Abst.\\,$\\mid$\\,H & $\\kappa$ & Prec. & Lift \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabularx}}
\\end{{table}}"""


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
    )
    path = paths.pipeline_path
    model_key = config_model_key(cfg)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"model:  {cfg.model.name} key={model_key}")
    print(f"in:     {path}")

    if not path.exists():
        raise SystemExit(f"no verified records at {path}")

    records = read_jsonl(path)
    if not records:
        raise SystemExit(f"no records in {path}")

    answerable = [r for r in records if bool(r.get("answerable", False))]
    unanswerable = [r for r in records if not bool(r.get("answerable", False))]

    strata: dict[str, Cross] = {}
    unverified_total = 0
    for name, subset in (("All", records), ("Answerable", answerable), ("Unanswerable", unanswerable)):
        cross, unverified = cross_of(subset, model_key)
        strata[name] = cross
        if name == "All":
            unverified_total = unverified

    print()
    print(f"% {strata['All'].n} verified responses, {unverified_total} without a verdict (excluded)")
    print()
    for name, cross in strata.items():
        print(
            f"% {name}: n={cross.n} halluc={cross.hallucinated} abst={cross.abstained} "
            f"| abst|G={cross.grnd_abst}/{cross.grounded} "
            f"abst|H={cross.hall_abst}/{cross.hallucinated} "
            f"prec={cross.hall_abst}/{cross.abstained}"
        )
    print()
    print(rates_table(strata))


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
