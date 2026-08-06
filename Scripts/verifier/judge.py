from __future__ import annotations

import random
import time
from collections.abc import Callable

from Scripts.verifier import plausibility, taxonomy
from Scripts.verifier.sections import split_sections
from Scripts.verifier.spans import derive_spans


def judge_record(
    record: dict,
    model_key: str,
    call_fn: Callable[[str], str],
    model: str,
    max_attempts: int = 4,
) -> dict:
    answer = record["responses"][model_key]["generated_text"]
    sections = split_sections(answer)
    prompt = taxonomy.build_prompt(record, sections)
    index = record["user_prompt_index"]
    answerable = bool(record["answerable"])

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            result = taxonomy.Result.model_validate_json(call_fn(prompt))

            failures = [
                plausibility.check_section(record, section, answer)
                for section in result.sections
            ]
            usable = [not f for f in failures]
            verdicts = [taxonomy.verdict(s) for s in result.sections]
            spans = derive_spans(result, answer, sections, verdicts, usable)

            hallucinated = any(v and ok for v, ok in zip(verdicts, usable))
            undecidable = (
                any(v and not ok for v, ok in zip(verdicts, usable))
                or not any(usable)
            )

            dumps = []
            for section, verdict, ok, failure in zip(
                result.sections, verdicts, usable, failures
            ):
                dumped = section.model_dump()
                dumped["hallucinated"] = verdict
                dumped["usable"] = ok
                dumped["plausibility_failures"] = failure
                dumps.append(dumped)

            return {
                "hallucinated": hallucinated,
                "hallucination_spans": spans,
                "label_undecidable": undecidable,
                "clueless": taxonomy.clueless(result),
                "analysis": result.context_summary,
                "sections": dumps,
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
