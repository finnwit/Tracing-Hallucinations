"""Judge the human-annotated benchmark with the Claude Opus 5 taxonomy and compare with the labels.

    python Scripts/verifier/try_claude_opus5.py
    python Scripts/verifier/try_claude_opus5.py --config configs/palma.yaml

Reads the compact benchmark input from prepare_verifier_benchmark.py, writes one verdict per
record and prints the confusion against human_hallucinated. verify.py keeps using
taxonomy_ragognizer.py.

This script was written by Claude Sonnet 5 (Large language model) Anthropic. (2026). https://claude.ai
"""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import ValidationError

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl, record_key, write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.common.utils import clean_generated_text, required_env
from Scripts.verifier import backends
from Scripts.verifier import taxonomy_claude_opus5 as taxonomy

MODEL_OUTPUT_ERRORS = (ValidationError, ValueError, RuntimeError)


def _correction_prompt(prompt: str, error: Exception) -> str:
    return (
        f"{prompt}\n\n"
        "### CORRECTION REQUIRED\n"
        "Your previous response failed validation with this error:\n"
        f"{error}\n\n"
        "Return a corrected result that follows every supplied schema "
        "constraint. Copy hallucination spans exactly from section_content."
    )


def judge_one(record: dict, model_key: str, call_fn, max_attempts: int, api_max_retries: int) -> dict:
    response = (record.get("responses") or {}).get(model_key)
    if response is None or not response.get("generated_text"):
        return {"error": f"no {model_key!r} response"}

    answer = clean_generated_text(response["generated_text"])
    try:
        prompt = taxonomy.build_prompt(record, answer)
    except ValueError as error:
        return {"error": str(error)}
    sections = taxonomy.split_sections(answer)
    context_text = (record.get("documents_str") or "").strip()
    validation_context = {
        "passages": {"P1": context_text},
        "expected_sections": [text for _, _, text in sections],
    }

    attempt_prompt = prompt
    last_error: Exception | None = None
    attempts = 0
    api_retries = 0
    while attempts < max_attempts:
        try:
            raw = call_fn(attempt_prompt)
            result = taxonomy.Result.model_validate_json(raw, context=validation_context)
            spans = taxonomy.resolve_spans(result, sections)
            return {
                "hallucinated": result.is_hallucinated,
                "num_spans": len(spans),
                "span_categories": [s["category"] for s in spans],
                "context_summary": result.context_summary,
                "overall_thoughts": result.overall_thoughts,
            }
        except MODEL_OUTPUT_ERRORS as error:
            last_error = error
            attempts += 1
            if attempts < max_attempts:
                attempt_prompt = _correction_prompt(prompt, error)
        except Exception as error:
            # transport, not judgement - retried with backoff, does not spend an attempt
            last_error = error
            api_retries += 1
            if api_retries > api_max_retries:
                break
            time.sleep(min(30.0, 2**api_retries) + random.random())

    return {"error": str(last_error)}


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.trial_input,
        annotations=layout.human_annotations,
        output_path=layout.opus_results,
    )
    model_key = config_model_key(cfg)

    key = required_env(step.api_key_env)
    call_fn = backends.build_call_fn(
        step.backend, step.model, taxonomy.Result, step.base_url, key,
        service_tier=step.service_tier,
    )

    records = read_jsonl(paths.pipeline_path)
    annotations = {record_key(r): r for r in read_jsonl(paths.annotations)}

    print(f"{len(records)} records, model={step.model}, workers={step.workers} -> {paths.output_path}", flush=True)
    layout.snapshot_config()

    lock = threading.Lock()
    results: list[dict] = [None] * len(records)  # type: ignore[list-item]
    completed = 0
    ok_count = 0
    error_count = 0
    start_time = time.monotonic()

    def process(i: int, record: dict) -> None:
        nonlocal completed, ok_count, error_count
        record_start = time.monotonic()
        outcome = judge_one(record, model_key, call_fn, step.max_attempts, step.api_max_retries)
        record_elapsed = time.monotonic() - record_start
        annotation = annotations.get(record_key(record), {})
        with lock:
            results[i] = {
                "user_prompt_index": record.get("user_prompt_index"),
                "answerable": record.get("answerable"),
                "human_hallucinated": annotation.get("human_hallucinated"),
                "human_declined": annotation.get("human_declined"),
                **outcome,
            }
            completed += 1
            if "error" in outcome:
                error_count += 1
                status = f"ERROR: {outcome['error'][:150]}"
            else:
                ok_count += 1
                status = f"ok hallucinated={outcome['hallucinated']} spans={outcome['num_spans']}"
            total_elapsed = time.monotonic() - start_time
            # flushed per record so a tail -f sees each one as it lands
            print(
                f"[{completed}/{len(records)}] idx={record.get('user_prompt_index')} "
                f"{status} ({record_elapsed:.1f}s, total {total_elapsed:.0f}s, "
                f"ok={ok_count} err={error_count})",
                flush=True,
            )
            if step.save_interval and completed % step.save_interval == 0:
                write_jsonl(paths.output_path, [r for r in results if r is not None])

    with ThreadPoolExecutor(max_workers=step.workers) as executor:
        futures = [executor.submit(process, i, record) for i, record in enumerate(records)]
        for future in as_completed(futures):
            future.result()

    write_jsonl(paths.output_path, results)
    print(f"Wrote {len(results)} results to {paths.output_path}", flush=True)

    # Comparison against human_hallucinated, where both a verdict and a label exist.
    scored = [r for r in results if "hallucinated" in r and r["human_hallucinated"] is not None]
    errored = [r for r in results if "error" in r]
    tp = sum(1 for r in scored if r["hallucinated"] and r["human_hallucinated"])
    tn = sum(1 for r in scored if not r["hallucinated"] and not r["human_hallucinated"])
    fp = sum(1 for r in scored if r["hallucinated"] and not r["human_hallucinated"])
    fn = sum(1 for r in scored if not r["hallucinated"] and r["human_hallucinated"])

    print(f"\n{len(errored)} failed after {step.max_attempts} attempt(s); {len(scored)} scored against human labels")
    print(f"confusion (judge vs. human): TP={tp} TN={tn} FP={fp} FN={fn}")
    if scored:
        accuracy = (tp + tn) / len(scored)
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) and precision == precision and recall == recall else float("nan")
        print(f"accuracy={accuracy:.3f} precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}")

    categories: dict[str, int] = {}
    for r in results:
        for category in r.get("span_categories", []):
            categories[category] = categories.get(category, 0) + 1
    if categories:
        print("span categories:", categories)


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
