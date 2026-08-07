"""Does the judge's evidence actually appear where it claims to?

The judge is asked for verbatim quotes so its verdicts can be checked rather
than trusted. A section whose quote cannot be found is marked unusable and
dropped from the denominator, so every false failure here silently discards a
record - and it discards them non-randomly, because long structural quotes come
overwhelmingly from well-grounded sections. The matching therefore has to
tolerate the ways models legitimately quote while still catching an invented
quote, which is the only thing this check exists to catch.

What is tolerated: whitespace and wrapping, unicode and typographic variants,
markdown emphasis, JSON escape sequences that survived decoding, quote marks the
model added to close an elided sentence, and elision itself. What is not: text
that is simply not there. An elided quote is split on the elision and every
fragment must still appear verbatim, so dropping or inventing one fails.

Fragment order is deliberately not checked. Models routinely assemble a quote
from passages in the order their argument needs rather than the order the source
prints them, and the evidentiary claim being audited is that the text exists in
the source - which is exactly what presence tests. Order would reject those
quotes without making invention meaningfully harder, since a fabricator has to
produce real fragments either way.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

from Scripts.verifier import taxonomy

_WS = re.compile(r"\s+")
# Escape sequences that survived JSON decoding, usually because the model
# escaped them twice ("\\n" decodes to a backslash and an 'n', not a newline).
_ESCAPED_WS = re.compile(r"\\+[nrt]")
_ESCAPED_CHAR = re.compile(r"\\+(.)")
# Emphasis the model adds or drops freely; the words around it are what matter.
_MARKUP = re.compile(r"[*`]+|~~")
# Where a quote skips material. Besides an explicit ellipsis: the chunk header
# that separates documents in the context, and a blank line - a quote that steps
# over one is stepping over a structural boundary and usually the prose inside
# it, whether or not the model marked the jump.
_ELISION = re.compile(
    r"""\s*(?: \.\s*\.\s*\.+           # ... with or without spaces between
             | …
             | \[\s*(?:\.\.\.|…)\s*\]  # bracketed elision
             | \#{4}                   # a document header in the context
             | (?:\\+[nr]\s*){2,}      # a blank line that survived as escapes
             | \n\s*\n                 # a literal blank line
          )\s*""",
    re.VERBOSE,
)
_QUOTE_MARKS = "'\""
_UNIFY = str.maketrans(
    {"‘": "'", "’": "'", "‛": "'", "“": '"', "”": '"', "‟": '"',
     "–": "-", "—": "-", "−": "-", " ": " "}
)

# A fragment shorter than this must match exactly: near-matching a short string
# is close to matching anything.
FUZZY_MIN_CHARS = 24
# One or two mistranscribed characters in a long fragment are a copying slip,
# not an invention. Below this the fragment is treated as absent.
FUZZY_RATIO = 0.92


def normalize(text: str) -> str:
    unified = unicodedata.normalize("NFKC", text).translate(_UNIFY)
    unescaped = _ESCAPED_CHAR.sub(r"\1", _ESCAPED_WS.sub(" ", unified))
    return _WS.sub(" ", _MARKUP.sub("", unescaped)).strip().casefold()


def fragments(quote: str) -> list[str]:
    """The quote's verbatim pieces, each of which must appear in the source."""
    pieces = (normalize(piece).strip(_QUOTE_MARKS).strip() for piece in _ELISION.split(quote))
    # Elision at either end, or between adjacent markers, yields empty pieces;
    # a piece of one or two characters carries no evidence either way.
    return [piece for piece in pieces if len(piece) > 2]


def _near_match(source: str, fragment: str) -> bool:
    """Does the fragment appear up to a few mistranscribed characters?"""
    if len(fragment) < FUZZY_MIN_CHARS:
        return False
    anchor = difflib.SequenceMatcher(None, source, fragment, autojunk=False)
    block = anchor.find_longest_match(0, len(source), 0, len(fragment))
    if not block.size:
        return False
    # Line the fragment up against the source using its longest common run,
    # then score that window as a whole.
    begin = max(0, block.a - block.b)
    window = source[begin : begin + len(fragment)]
    return difflib.SequenceMatcher(None, window, fragment, autojunk=False).ratio() >= FUZZY_RATIO


def contains(source: str, quote: str) -> bool:
    """Does every fragment of `quote` appear in `source`?"""
    pieces = fragments(quote)
    if not pieces:
        return False
    haystack = normalize(source)
    return all(piece in haystack or _near_match(haystack, piece) for piece in pieces)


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
