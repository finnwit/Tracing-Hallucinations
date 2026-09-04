"""Hallucination rates and response lengths behind Table 5.1.

Llama 3.1 8B and Mistral 7B are read off RAGognize's own annotations, Qwen3-4B off
this run's verified file. Prints only, no output file.

    python Scripts/ragognize_rates.py
    python Scripts/ragognize_rates.py --config configs/palma.yaml
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.common.utils import (
    annotate_cumulative_targets,
    clean_generated_text,
    cum_concat,
    sentence_split,
)
from Scripts.generate import load_dataset
from Scripts.verifier import taxonomy_ragognizer as taxonomy

SPLITS = ("train", "validation", "test")
GROUPS = ("all", "answerable", "unanswerable")


def hallucination_spans(response: dict[str, Any]) -> list[dict[str, Any]]:
    """The dataset's valid character spans, in the shape verify.py writes them."""
    analysis = response["details"]["annotations"]["original_output"]["hallucinations_analysis"]
    return [
        {
            "text": span["text"],
            "explanation": analysis,
            "category": taxonomy.SPAN_CATEGORIES[0],
            "start": span["start"],
            "end": span["end"],
            "span_found": True,
            "section_index": None,
            "reason": "hallucination",
        }
        for span in response["hallucinations"]
        if span.get("valid")
    ]


def sentence_data(text: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cumulative sentences, segmented the way generate.py segments its answers."""
    split_sentences: list[str] = []
    starts: list[int] = []
    cursor = 0
    for sentence in sentence_split(text):
        start = text.find(sentence, cursor)
        if start < 0:
            continue
        split_sentences.append(sentence)
        starts.append(start)
        cursor = start + len(sentence)

    rows = [
        {"target": None, "cum_sentence": cumulative, "internal_states": {}}
        for cumulative in cum_concat(text, split_sentences, starts)
    ]
    return annotate_cumulative_targets(text, rows, spans)


def verdict(response: dict[str, Any], dataset_name: str) -> dict[str, Any]:
    """The verify.py result block, read off the dataset's annotations."""
    annotations = response["details"]["annotations"]["original_output"]
    hallucinated = bool(
        annotations["completely_hallucinated"] or annotations["partially_hallucinated"]
    )
    spans = hallucination_spans(response)
    return {
        "hallucinated": hallucinated,
        "hallucination_spans": spans,
        "sentence_data": sentence_data(clean_generated_text(response["text"]), spans),
        "cluelessness_analysis": annotations["cluelessness_analysis"],
        "clueless": bool(annotations["cluelessness"]),
        "hallucinations_analysis": annotations["hallucinations_analysis"],
        "hallucination_as_a_whole_analysis": annotations["hallucination_as_a_whole_analysis"],
        "completely_hallucinated": bool(annotations["completely_hallucinated"]),
        "partially_hallucinated": bool(annotations["partially_hallucinated"]),
        "addressed_user_request_analysis": annotations["addressed_user_request_analysis"],
        "addressed_user_request": bool(annotations["addressed_user_request"]),
        "correct_language_analysis": None,
        "correct_language": None,
        "verifier_model": dataset_name,
        "verifier_taxonomy": taxonomy.NAME,
        "verifier_prompt_version": taxonomy.VERSION,
    }


def llama_mistral_rates(ds, response_key: str) -> dict[str, dict[str, int]]:
    res = {g: dict(n=0, hsamp=0, sent=0, hsent=0) for g in GROUPS}
    for split in SPLITS:
        if split not in ds:
            continue
        for row in ds[split]:
            resp = row["responses"].get(response_key)
            if resp is None:
                continue
            v = verdict(resp, "RAGognize")
            groups = ["all", "answerable" if row["answerable"] else "unanswerable"]
            spans = [(s["start"], s["end"]) for s in v["hallucination_spans"]]
            sd = v["sentence_data"]
            prev = 0
            hs = 0
            for s in sd:
                cur = len(s["cum_sentence"])
                a, b = prev, cur
                prev = cur
                if any(st < b and en > a for st, en in spans):
                    hs += 1
            for g in groups:
                res[g]["n"] += 1
                res[g]["hsamp"] += 1 if v["hallucinated"] else 0
                res[g]["sent"] += len(sd)
                res[g]["hsent"] += hs
    return res


def qwen_rates(records: list[dict], response_key: str) -> dict[str, dict[str, int]]:
    res = {g: dict(n=0, failed=0, hsamp=0, sent=0, hsent=0) for g in GROUPS}
    for r in records:
        groups = ["all", "answerable" if r.get("answerable") else "unanswerable"]
        resp = r["responses"][response_key]
        failed = resp.get("hallucinated") is None or resp.get("verification_error")
        spans = [
            (s["start"], s["end"])
            for s in (resp.get("hallucination_spans") or [])
            if isinstance(s, dict) and s.get("start") is not None
        ]
        prev = 0
        sent = 0
        hsent = 0
        for s in resp.get("sentence_data") or []:
            sent += 1
            cur = len(s.get("cum_sentence", ""))
            a, b = prev, cur
            prev = cur
            if any(st < b and en > a for st, en in spans):
                hsent += 1
        for g in groups:
            res[g]["n"] += 1
            if failed:
                res[g]["failed"] += 1
                continue
            res[g]["hsamp"] += 1 if resp.get("hallucinated") else 0
            res[g]["sent"] += sent
            res[g]["hsent"] += hsent
    return res


def lengths(ds, response_key: str) -> dict[tuple[str, int], list[int]]:
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])
    for split in SPLITS:
        for row in ds[split]:
            r = row["responses"][response_key]
            text = r["text"] or ""
            label = int(bool(r["hallucinations"]))
            vals = [
                1,
                len(r["details"]["token_starts"] or []),
                len(text.split()),
                len(text),
                len(r["hallucinations"]),
            ]
            for key in [(split, label), ("total", label)]:
                agg[key] = [a + b for a, b in zip(agg[key], vals)]
    return agg


def print_rates(res: dict[str, dict[str, int]]) -> None:
    for g in GROUPS:
        d = res[g]
        ok = d["n"] - d.get("failed", 0)
        print("  %-12s n=%d failed=%d halluc_resp=%d (%.2f%%)  sent=%d halluc_sent=%d (%.2f%%)" % (
            g, d["n"], d.get("failed", 0), d["hsamp"], d["hsamp"] / ok * 100,
            d["sent"], d["hsent"], d["hsent"] / d["sent"] * 100))


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.verified(cfg.verify.model, taxonomy.NAME, taxonomy.VERSION),
    )
    model_key = config_model_key(cfg)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"in:     {paths.pipeline_path}")

    ds = load_dataset(cfg.dataset.name, cfg.generate.split_seed)

    for key in step.response_keys:
        print("===", key)
        print_rates(llama_mistral_rates(ds, key))
        print("  mean per response: token_starts, words, chars, hallucination spans")
        for k, v in sorted(lengths(ds, key).items()):
            print(k, v[0], [round(x / v[0], 4) for x in v[1:]])

    if paths.pipeline_path.exists():
        print("===", model_key, "(verified file)")
        print_rates(qwen_rates(read_jsonl(paths.pipeline_path), model_key))


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
