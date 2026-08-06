from __future__ import annotations

from Scripts.verifier import taxonomy
from Scripts.verifier.sections import Section


def derive_spans(
    result: taxonomy.Result,
    answer: str,
    sections: list[Section],
    verdicts: list[bool],
    usable: list[bool],
) -> list[dict]:
    bounds_by_index = {i: (s, e) for i, (s, e, _) in enumerate(sections, 1)}
    spans: list[dict] = []

    for position, section in enumerate(result.sections):
        if not verdicts[position] or not usable[position]:
            continue

        bounds = bounds_by_index[section.section_index]

        for info in taxonomy.span_infos(section):
            text = info.text
            start = answer.find(text, bounds[0], bounds[1])
            found = start != -1
            if not found:
                start, text = bounds[0], answer[bounds[0] : bounds[1]]

            spans.append(
                {
                    "text": text,
                    "explanation": info.explanation,
                    "category": info.category,
                    "start": start,
                    "end": start + len(text),
                    "span_found": found,
                    "section_index": section.section_index,
                    "reason": info.reason,
                }
            )

    return spans
