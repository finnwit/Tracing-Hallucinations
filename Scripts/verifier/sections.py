from __future__ import annotations

import re

Section = tuple[int, int, str]

TRAILING_SPECIAL = re.compile(r"(?:\s*<\|[^|>]*\|>)+\s*$")
CLOSERS = "\"')]”’»"
ABBREV = {
    "mr", "mrs", "ms", "dr", "st", "no", "vs", "jr", "sr", "etc", "e.g", "i.e",
    "al", "prof", "approx", "inc", "ltd", "co", "fig", "vol", "pp", "ca",
}


def split_sections(text: str, min_len: int = 25) -> list[Section]:
    body = TRAILING_SPECIAL.sub("", text)
    cuts: list[int] = []
    i, n = 0, len(body)
    while i < n:
        if body[i] in ".!?":
            j = i + 1
            while j < n and body[j] in CLOSERS:
                j += 1
            if j >= n or body[j].isspace():
                tail = re.search(r"([A-Za-z.]+)\.$", body[: i + 1])
                if not (tail and tail.group(1).lower().rstrip(".") in ABBREV):
                    cuts.append(j)
            i = j
        elif body[i] == "\n":
            cuts.append(i)
            i += 1
        else:
            i += 1
    if not cuts or cuts[-1] < n:
        cuts.append(n)

    sections: list[Section] = []
    start = 0
    for cut in cuts:
        seg = body[start:cut]
        if not seg.strip():
            start = cut
            continue
        s = start + (len(seg) - len(seg.lstrip()))
        e = cut - (len(seg) - len(seg.rstrip()))
        if sections and (e - s) < min_len:
            prev_start = sections[-1][0]
            sections[-1] = (prev_start, e, body[prev_start:e])
        else:
            sections.append((s, e, body[s:e]))
        start = cut
    return sections


def numbered(sections: list[Section]) -> str:
    return "\n".join(
        f"#### SECTION {i}:\n{text}" for i, (_, _, text) in enumerate(sections, 1)
    )
