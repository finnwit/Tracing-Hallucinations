from __future__ import annotations

import re
import unicodedata

from Scripts.verifier import taxonomy

_WS = re.compile(r"\s+")
_UNIFY = str.maketrans(
    {"‘": "'", "’": "'", "‛": "'", "“": '"', "”": '"', "‟": '"',
     "–": "-", "—": "-", "−": "-", " ": " "}
)


def normalize(text: str) -> str:
    unified = unicodedata.normalize("NFKC", text).translate(_UNIFY)
    return _WS.sub(" ", unified).strip().casefold()


def contains(source: str, quote: str) -> bool:
    return normalize(quote) in normalize(source)


def check_section(
    record: dict, section: taxonomy.SectionJudgment, answer: str
) -> list[str]:
    failures = []
    for check in taxonomy.quote_checks(record, section, answer):
        if not check.quote.strip():
            failures.append(f"{check.field} is empty but required")
        elif not contains(check.source, check.quote):
            failures.append(f"{check.field} not in {check.source_name}: {check.quote[:80]!r}")

    for info in taxonomy.span_infos(section):
        if not contains(section.section_content, info.text):
            failures.append(f"span not in its section: {info.text[:80]!r}")
    return failures
