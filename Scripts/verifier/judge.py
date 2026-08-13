from __future__ import annotations

import random
import time
from collections.abc import Callable

from Scripts.verifier import taxonomy_ragognizer as taxonomy
from Scripts.verifier.sections import TRAILING_SPECIAL


def _occurrences(text: str, substring: str) -> list[int]:
    positions = []
    start = 0
    while True:
        position = text.find(substring, start)
        if position < 0:
            return positions
        positions.append(position)
        start = position + 1


def _locate_span(answer: str, context: str, substring: str) -> int:
    """Locate a substring, using its surrounding quote when it is repeated."""
    relative = context.find(substring)
    if relative >= 0:
        candidates = [position + relative for position in _occurrences(answer, context)]
        candidates = [
            position
            for position in candidates
            if answer[position : position + len(substring)] == substring
        ]
        if len(candidates) == 1:
            return candidates[0]

    candidates = _occurrences(answer, substring)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"hallucination span is not in the response: {substring!r}")
    raise ValueError(
        "hallucination span occurs more than once and its context does not "
        f"disambiguate it: {substring!r}"
    )


def _derive_spans(result: taxonomy.Result, answer: str) -> list[dict]:
    if result.completely_hallucinated:
        return [
            {
                "text": answer,
                "explanation": result.hallucination_as_a_whole_analysis,
                "category": "hallucination",
                "start": 0,
                "end": len(answer),
                "span_found": True,
                "section_index": None,
                "reason": "hallucination",
            }
        ]

    spans = []
    for hallucination in result.hallucinations:
        text = hallucination.final_substring
        start = _locate_span(answer, hallucination.substring_with_context, text)
        spans.append(
            {
                "text": text,
                "explanation": hallucination.substring_analysis,
                "category": "hallucination",
                "start": start,
                "end": start + len(text),
                "span_found": True,
                "section_index": None,
                "reason": "hallucination",
            }
        )
    return spans


def judge_record(
    record: dict,
    model_key: str,
    call_fn: Callable[[str], str],
    model: str,
    max_attempts: int = 4,
) -> dict:
    raw_answer = record["responses"][model_key]["generated_text"]
    answer = TRAILING_SPECIAL.sub("", raw_answer)
    prompt = taxonomy.build_prompt(record, answer)
    index = record["user_prompt_index"]
    answerable = bool(record["answerable"])

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = taxonomy.Result.model_validate_json(call_fn(prompt))

            hallucinated = (
                result.completely_hallucinated
                or result.partially_hallucinated
            )
            spans = _derive_spans(result, answer)

            return {
                "hallucinated": hallucinated,
                "hallucination_spans": spans,
                "label_undecidable": False,
                "clueless": result.cluelessness,
                "analysis": result.hallucinations_analysis,
                "hallucinations_analysis": result.hallucinations_analysis,
                "hallucination_as_a_whole_analysis": (
                    result.hallucination_as_a_whole_analysis
                ),
                "completely_hallucinated": result.completely_hallucinated,
                "partially_hallucinated": result.partially_hallucinated,
                "cluelessness_analysis": result.cluelessness_analysis,
                "addressed_user_request_analysis": (
                    result.addressed_user_request_analysis
                ),
                "addressed_user_request": result.addressed_user_request,
                "correct_language_analysis": result.correct_language_analysis,
                "correct_language": result.correct_language,
                "verifier_model": model,
                "verifier_taxonomy": taxonomy.NAME,
                "verifier_prompt_version": taxonomy.VERSION,
            }
        except Exception as error:
            last_error = error
            if attempt < max_attempts:
                delay = 2**attempt + random.random()
                print(f"[RETRY {attempt}] {index}: {error} ({delay:.1f}s)", flush=True)
                time.sleep(delay)

    print(f"[ERROR] {index} answerable={answerable}: {last_error}", flush=True)
    return {
        "hallucinated": None,
        "hallucination_spans": None,
        "label_undecidable": None,
        "analysis": f"error: {last_error}",
    }
