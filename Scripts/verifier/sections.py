from __future__ import annotations

import re

from Scripts.common.utils import sentence_split

Section = tuple[int, int, str]

TRAILING_SPECIAL = re.compile(r"(?:\s*<\|[^|>]*\|>)+\s*$")


def split_sections(text: str, min_len: int = 25) -> list[Section]:
    body = TRAILING_SPECIAL.sub("", text)
    sections: list[Section] = []
    cursor = 0
    for sentence in sentence_split(body):
        start = body.find(sentence, cursor)
        if start < 0:
            continue
        end = start + len(sentence)
        cursor = end
        if sections and len(sentence) < min_len:
            prev_start = sections[-1][0]
            sections[-1] = (prev_start, end, body[prev_start:end])
        else:
            sections.append((start, end, sentence))
    return sections


def numbered(sections: list[Section]) -> str:
    return "\n".join(
        f"#### SECTION {i}:\n{text}" for i, (_, _, text) in enumerate(sections, 1)
    )
