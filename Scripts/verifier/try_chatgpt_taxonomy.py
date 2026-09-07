"""Judge the human-annotated benchmark with the ChatGPT taxonomy.

    python Scripts/verifier/try_chatgpt_taxonomy.py
    python Scripts/verifier/try_chatgpt_taxonomy.py --config configs/palma.yaml

Sends the ChatGPT_taxonomy prompt and schema to Gemini and writes one row per benchmark record,
next to the human label. The input must hold exactly the annotated records. Rows that already
succeeded are kept, so a rerun resumes.
"""

from __future__ import annotations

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
from Scripts.common.utils import clean_generated_text, required_env
from Scripts.verifier import ChatGPT_taxonomy as taxonomy

MODEL_OUTPUT_ERRORS = (ValidationError, ValueError, RuntimeError)


def build_gemini_call_fn(
    model: str,
    key: str,
    service_tier: str,
    max_output_tokens: int,
):
    """Gemini caller using JSON Schema rather than legacy OpenAPI schema.

    ChatGPT_taxonomy deliberately uses ``extra='forbid'``, which emits
    ``additionalProperties: false``. Gemini supports that through
    response_json_schema; its older response_schema transport rejects it.
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    config_kwargs = {}
    if service_tier == "flex":
        config_kwargs["service_tier"] = "flex"
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=taxonomy.RAGHallucinationJudgment.model_json_schema(),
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


def build_prompt(record: dict, answer: str) -> str:
    question = (record.get("user_prompt") or "").strip()
    context = (record.get("documents_str") or "").strip()
    if not context:
        raise ValueError(f"record {record.get('user_prompt_index')} has no documents_str")
    user_message = taxonomy.build_user_message(question, context, answer)
    return f"{taxonomy.SYSTEM_PROMPT}\n\n{user_message}"


def correction_prompt(prompt: str, error: Exception) -> str:
    return (
        f"{prompt}\n\n"
        "### CORRECTION REQUIRED\n"
        "Your previous response failed validation with this error:\n"
        f"{error}\n\n"
        "Return a corrected result matching the supplied schema. Preserve every "
        "section and hallucination substring exactly as it appears in the answer."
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
    try:
        prompt = build_prompt(record, answer)
    except ValueError as error:
        return {"error": str(error)}

    attempt_prompt = prompt
    last_error: Exception | None = None
    attempts = 0
    api_retries = 0

    while attempts < max_attempts:
        try:
            raw = call_fn(attempt_prompt)
            result = taxonomy.RAGHallucinationJudgment.model_validate_json(raw)
            taxonomy.validate_sections_against_answer(result, answer)
            return {
                "hallucinated": result.overall_hallucination,
                "num_spans": sum(len(section.unsupported_spans) for section in result.sections),
                "raw_judge_response": raw,
                "judgment": result.model_dump(mode="json"),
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
        output_path=layout.chatgpt_results,
    )
    model_key = config_model_key(cfg)

    records = read_jsonl(paths.pipeline_path)
    annotations_list = read_jsonl(paths.annotations)
    annotations = {record_key(row): row for row in annotations_list}
    if len(annotations) != len(annotations_list):
        raise SystemExit("benchmark contains duplicate record keys")

    input_keys = [record_key(row) for row in records]
    annotation_keys = [record_key(row) for row in annotations_list]
    if input_keys != annotation_keys:
        raise SystemExit(
            "the pipeline input must contain exactly the benchmark records in benchmark order"
        )

    completed: dict[tuple[int, bool], dict] = {}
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
        step.model,
        key,
        step.service_tier,
        step.max_output_tokens,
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
            record,
            model_key,
            call_fn,
            step.max_attempts,
            step.api_max_retries,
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
            "taxonomy": "ChatGPT",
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
