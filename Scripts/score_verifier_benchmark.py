"""Judges against the human-annotated benchmark responses.

    python Scripts/score_verifier_benchmark.py --config configs/score-verifier-benchmark.yaml

Joins each judge's verified records to the human annotations by (user_prompt_index,
answerable) and prints TP/FP/FN/TN, precision, recall, F1 and Cohen's kappa, once
per response and once per sentence. A response without a verdict is dropped from
both levels. At sentence level a response is skipped when the judge's segmentation
and the human one differ in length.
"""

from __future__ import annotations

from Scripts.common.config import Config, config_from_cli
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import iter_jsonl, read_jsonl, record_key
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.verifier import taxonomy_ragognizer as taxonomy


def scan(path, human: dict, model_key: str) -> dict:
    want = {k[0] for k in human}
    out = {}
    for record in iter_jsonl(path):
        i = record["user_prompt_index"]
        if i not in want:
            continue
        k = record_key(record)
        if k not in human:
            continue
        r = record["responses"][model_key]
        out[k] = {
            "hall": r.get("hallucinated"),
            "sent": [s.get("target") for s in (r.get("sentence_data") or [])],
            "err": r.get("verification_error"),
        }
    return out


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if not n:
        return float("nan")
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe != 1 else float("nan")


def met(pairs):
    tp = fp = fn = tn = 0
    for h, v in pairs:
        if v and h:
            tp += 1
        elif v:
            fp += 1
        elif h:
            fn += 1
        else:
            tn += 1
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    F = 2 * P * R / (P + R) if P == P and R == R and P + R else float("nan")
    return dict(n=tp + fp + fn + tn, TP=tp, FP=fp, FN=fn, TN=tn, P=P, R=R, F=F,
                K=kappa(tp, fp, fn, tn))


def score(got: dict, human: dict) -> dict:
    rp = []
    sp = []
    nov = 0
    seg = 0
    for k, hr in human.items():
        g = got.get(k)
        if not g or g["hall"] is None:
            nov += 1
            continue
        rp.append((bool(hr["human_hallucinated"]), bool(g["hall"])))
        hs = hr["sentence_hallucinated"]
        vs = g["sent"]
        if len(hs) != len(vs):
            seg += 1
            continue
        sp += [(bool(a), bool(b)) for a, b in zip(hs, vs)]
    return dict(resp=met(rp), sent=met(sp), nov=nov, seg=seg)


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(layout, step, annotations_path=layout.human_annotations)

    human = {}
    for r in read_jsonl(paths.annotations_path):
        human[(r["user_prompt_index"], bool(r["answerable"]))] = r

    if step.runs is None:
        runs = [(cfg, layout)]
    else:
        runs = []
        for path in step.runs:
            run_cfg = config_from_cli(None, ["--config", path])
            runs.append((run_cfg, RunLayout(run_cfg)))

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"annotations: {paths.annotations_path} ({len(human)} responses)")

    res = {}
    for run_cfg, run_layout in runs:
        name = run_cfg.verify.model
        run_paths = resolve_paths(
            run_layout, run_cfg.verify,
            output_path=run_layout.verified(name, taxonomy.NAME, taxonomy.VERSION),
        )
        print(f"in:     {run_paths.output_path}")
        if not run_paths.output_path.exists():
            raise SystemExit(f"no verified records at {run_paths.output_path}")
        got = scan(run_paths.output_path, human, config_model_key(run_cfg))
        res[name] = score(got, human)

    for lvl, title in (("resp", "response level"), ("sent", "sentence level")):
        print(f"\n-- {title}")
        print("%-24s %4s %4s %4s %4s %4s %7s %7s %7s %6s %6s %6s"
              % ("model", "n", "TP", "FP", "FN", "TN", "prec", "rec", "F1", "kappa", "no-v", "segm"))
        for name, m in res.items():
            r = m[lvl]
            print("%-24s %4d %4d %4d %4d %4d %6.1f%% %6.1f%% %6.1f%% %6.2f %6d %6d"
                  % (name, r["n"], r["TP"], r["FP"], r["FN"], r["TN"], r["P"] * 100,
                     r["R"] * 100, r["F"] * 100, r["K"], m["nov"], m["seg"]))


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
