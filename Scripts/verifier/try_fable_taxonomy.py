"""Judge the human-annotated benchmark with the Fable taxonomy.

    python Scripts/verifier/try_fable_taxonomy.py
    python Scripts/verifier/try_fable_taxonomy.py --config configs/palma.yaml

Sends the Fable_taxonomy prompt and schema to Gemini and writes one row per benchmark record,
next to the human label. A record counts as hallucinated when any unsupported span resolves.
Rows that already succeeded are kept, so a rerun resumes.
"""

from __future__ import annotations

import copy
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import ValidationError

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.io import read_jsonl, record_key
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.common.utils import clean_generated_text, required_env, sentence_split
from Scripts.verifier import Fable_taxonomy as taxonomy

MODEL_OUTPUT_ERRORS = (ValidationError, ValueError, RuntimeError)


def ordered_json_schema() -> dict:
    """Preserve the Pydantic field order required by the Fable prompt."""
    schema = copy.deepcopy(taxonomy.JudgeResponse.model_json_schema())

    def visit(node) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["propertyOrdering"] = list(properties)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


def build_gemini_call_fn(
    model: str,
    key: str,
    service_tier: str,
    max_output_tokens: int,
):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    config_kwargs = {}
    if service_tier == "flex":
        config_kwargs["service_tier"] = "flex"
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=ordered_json_schema(),
        temperature=0,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        **config_kwargs,
    )

    def call(prompt: str) -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        candidates = response.candidates or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        if finish is not None and str(finish).endswith("MAX_TOKENS"):
            raise RuntimeError("response truncated at max_output_tokens")
        return response.text

    return call


def sections_for(answer: str) -> list[str]:
    sections = sentence_split(answer)
    return sections or [answer]


def build_prompt(record: dict, sections: list[str]) -> str:
    context = (record.get("documents_str") or "").strip()
    if not context:
        raise ValueError(f"record {record.get('user_prompt_index')} has no documents_str")
    user_prompt = taxonomy.JUDGE_USER_TEMPLATE.format(
        context=context,
        question=(record.get("user_prompt") or "").strip(),
        numbered_sections=taxonomy.format_sections(sections),
    )
    return f"{taxonomy.JUDGE_SYSTEM_PROMPT}\n\n{user_prompt}"


def validate_and_resolve(
    result: taxonomy.JudgeResponse,
    expected_sections: list[str],
    answer: str,
) -> list[dict]:
    if len(result.sections) != len(expected_sections):
        raise ValueError(
            f"expected {len(expected_sections)} sections, got {len(result.sections)}"
        )

    global_cursor = 0
    all_spans: list[dict] = []
    for index, (section, expected) in enumerate(zip(result.sections, expected_sections)):
        if section.section_index != index:
            raise ValueError(
                f"section_index must be 0..n-1 in order; got {section.section_index} at {index}"
            )
        if section.section_content != expected:
            raise ValueError(f"section {index} was not copied verbatim")
        if (section.declines or not section.asserts_content) and section.unsupported_spans:
            raise ValueError(
                f"section {index} cannot contain spans when it declines or asserts no content"
            )
        has_conflict = any(span.contradicts for span in section.unsupported_spans)
        if section.contradicts_context != has_conflict:
            raise ValueError(
                f"section {index} contradicts_context is inconsistent with its spans"
            )

        section_start = answer.find(expected, global_cursor)
        if section_start < 0:
            raise ValueError(f"section {index} cannot be located in the original answer")
        global_cursor = section_start + len(expected)

        resolved = taxonomy.resolve_spans(section.section_content, section.unsupported_spans)
        if len(resolved) != len(section.unsupported_spans):
            raise ValueError(f"one or more spans in section {index} could not be resolved")
        for span in resolved:
            item = span.model_dump(mode="json")
            item.update(
                section_index=index,
                global_start=section_start + span.start,
                global_end=section_start + span.end,
            )
            all_spans.append(item)
    return all_spans


def correction_prompt(prompt: str, error: Exception) -> str:
    return (
        f"{prompt}\n\n"
        "### CORRECTION REQUIRED\n"
        "Your previous response failed validation with this error:\n"
        f"{error}\n\n"
        "Return a corrected JSON result. Keep every section and unsupported span "
        "character-for-character identical to the numbered response sections."
    )


def judge_one(
    record: dict,
    model_key: str,
    call_fn,
    max_attempts: int,
    api_max_retries: int,
) -> dict:
    response = (record.get("responses") or {}).get(model_key)
    if response is None or not response.get("generated_text"):
        return {"error": f"no {model_key!r} response"}
    answer = clean_generated_text(response["generated_text"])
    sections = sections_for(answer)
    try:
        prompt = build_prompt(record, sections)
    except ValueError as error:
        return {"error": str(error)}

    attempt_prompt = prompt
    last_error: Exception | None = None
    attempts = 0
    api_retries = 0
    while attempts < max_attempts:
        try:
            raw = call_fn(attempt_prompt)
            result = taxonomy.JudgeResponse.model_validate_json(raw)
            resolved_spans = validate_and_resolve(result, sections, answer)
            return {
                "hallucinated": bool(resolved_spans),
                "num_spans": len(resolved_spans),
                "raw_judge_response": raw,
                "judgment": result.model_dump(mode="json"),
                "resolved_spans": resolved_spans,
            }
        except MODEL_OUTPUT_ERRORS as error:
            last_error = error
            attempts += 1
            if attempts < max_attempts:
                attempt_prompt = correction_prompt(prompt, error)
        except Exception as error:
            last_error = error
            api_retries += 1
            if api_retries > api_max_retries:
                break
            time.sleep(min(60.0, 2**api_retries) + random.random())
    return {"error": str(last_error)}


def append_jsonl(path: Path, row: dict, lock: threading.Lock) -> None:
    encoded = json.dumps(row, ensure_ascii=False)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
            handle.flush()


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.trial_input,
        annotations=layout.human_annotations,
        output_path=layout.fable_results,
    )
    model_key = config_model_key(cfg)

    records = read_jsonl(paths.pipeline_path)
    annotations_list = read_jsonl(paths.annotations)
    annotations = {record_key(row): row for row in annotations_list}
    if len(annotations) != len(annotations_list):
        raise SystemExit("benchmark contains duplicate record keys")
    if [record_key(row) for row in records] != [record_key(row) for row in annotations_list]:
        raise SystemExit(
            "the pipeline input must contain exactly the benchmark records in benchmark order"
        )

    completed = {}
    if paths.output_path.exists():
        for row in read_jsonl(paths.output_path):
            if "error" not in row:
                completed[record_key(row)] = row
    pending = [row for row in records if record_key(row) not in completed]
    if not pending:
        print(f"Nothing to do; {len(completed)} successful results already in {paths.output_path}")
        return

    key = required_env(step.api_key_env)
    call_fn = build_gemini_call_fn(
        step.model, key, step.service_tier, step.max_output_tokens
    )
    print(
        f"{len(pending)} pending benchmark records, model={step.model}, "
        f"service_tier={step.service_tier}, workers={step.workers} -> {paths.output_path}",
        flush=True,
    )
    layout.snapshot_config()

    output_lock = threading.Lock()
    progress_lock = threading.Lock()
    progress = {"completed": 0, "ok": 0, "error": 0}
    start = time.monotonic()

    def process(record: dict) -> None:
        outcome = judge_one(
            record, model_key, call_fn, step.max_attempts, step.api_max_retries
        )
        response = record["responses"][model_key]
        annotation = annotations[record_key(record)]
        result = {
            "user_prompt_index": record.get("user_prompt_index"),
            "answerable": bool(record.get("answerable")),
            "split": record.get("split"),
            "human_hallucinated": annotation.get("human_hallucinated"),
            "human_declined": annotation.get("human_declined"),
            "generator_response": clean_generated_text(response["generated_text"]),
            "judge_model": step.model,
            "taxonomy": "Fable",
            **outcome,
        }
        append_jsonl(paths.output_path, result, output_lock)
        with progress_lock:
            progress["completed"] += 1
            kind = "error" if "error" in outcome else "ok"
            progress[kind] += 1
            status = (
                f"ERROR: {outcome['error'][:120]}"
                if kind == "error"
                else f"hallucinated={outcome['hallucinated']} spans={outcome['num_spans']}"
            )
            print(
                f"[{progress['completed']}/{len(pending)}] "
                f"idx={record.get('user_prompt_index')} {status} "
                f"(elapsed={time.monotonic() - start:.0f}s, "
                f"ok={progress['ok']} err={progress['error']})",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=step.workers) as executor:
        futures = [executor.submit(process, record) for record in pending]
        for future in as_completed(futures):
            future.result()
    print(
        f"Finished: ok={progress['ok']} errors={progress['error']} output={paths.output_path}",
        flush=True,
    )


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
