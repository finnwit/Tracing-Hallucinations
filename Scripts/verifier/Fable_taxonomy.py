"""LLM-as-a-Judge for RAG hallucination detection.

Taxonomy: Niu et al. 2024 (RAGTruth), hallucinations are either conflict (contradicts the
retrieved context) or baseless information (unsupported by the context), each in an evident or
subtle form.
"""

from enum import Enum
from pydantic import BaseModel, Field


class Severity(str, Enum):
    EVIDENT = "evident"
    SUBTLE = "subtle"


class UnsupportedSpan(BaseModel):
    span_thoughts: str = Field(
        description="Reasoning: why this span is hallucinated, and whether it "
                    "conflicts with the context or is baseless. Written BEFORE "
                    "the labels below."
    )
    text: str = Field(
        description="Exact, verbatim substring of the response section — "
                    "character-for-character, including punctuation, casing, "
                    "whitespace and any typos. Never paraphrased."
    )
    contradicts: bool = Field(
        description="True = CONFLICT (contradicts the context). "
                    "False = BASELESS INFORMATION (absent from the context)."
    )
    severity: Severity = Field(
        description="'evident' or 'subtle' per Niu et al. 2024."
    )


class SectionJudgement(BaseModel):
    section_index: int
    section_content: str = Field(
        description="Verbatim copy of the response section being judged."
    )

    declines_thoughts: str = Field(
        description="Reasoning about whether this section is a refusal / "
                    "abstention (e.g. 'the context does not contain...')."
    )
    declines: bool

    asserts_content_thoughts: str = Field(
        description="Reasoning about whether the section makes factual, "
                    "checkable claims at all (vs. greetings, hedges, "
                    "meta-commentary)."
    )
    asserts_content: bool

    support_thoughts: str = Field(
        description="Reasoning: locate the context passage(s) most relevant "
                    "to this section's claims and compare claim-by-claim."
    )
    context_quote: str = Field(
        description="Verbatim quote of the most relevant context passage. "
                    "Empty string if nothing in the context relates."
    )
    contradicts_context: bool = Field(
        description="True iff any claim in this section conflicts with the "
                    "context (section-level aggregate of the spans)."
    )

    unsupported_spans: list[UnsupportedSpan] = Field(
        description="All hallucinated spans in this section. Empty if fully "
                    "supported (or the section declines / asserts nothing)."
    )


class JudgeResponse(BaseModel):
    context_summary: str = Field(
        description="Brief summary of what the retrieved context does and "
                    "does not establish. Written first, before any judging."
    )
    sections: list[SectionJudgement]


JUDGE_SYSTEM_PROMPT = """\
You are a meticulous annotator for RAG (Retrieval-Augmented Generation) \
faithfulness. You will receive:
1. CONTEXT: the retrieved passages given to a generator model,
2. QUESTION: the user question (if available),
3. RESPONSE: the generator's answer, pre-split into numbered sections.

Your task is to detect hallucinations in the RESPONSE, judged ONLY against \
the CONTEXT. General world knowledge, plausibility, or your own beliefs are \
IRRELEVANT: a true statement is still a hallucination if the context does \
not support it, and a false statement is NOT a hallucination if the context \
asserts it.

## Taxonomy (Niu et al. 2024, RAGTruth)

A hallucinated span is exactly one of:

A. CONFLICT — the span contradicts information in the context.
   - EVIDENT CONFLICT: directly and verifiably contradicts the context; \
typically wrong numbers, dates, names, entities, or a negated/reversed claim.
   - SUBTLE CONFLICT: deviates from or distorts the context in a way that \
changes the meaning — e.g. replacing a term with a non-equivalent one, \
shifting a hedge into a certainty, changing scope ("some" -> "all"), or \
altering a causal/temporal relation.

B. BASELESS INFORMATION — the span is not supported by the context at all.
   - EVIDENT BASELESS: clearly fabricated specifics absent from the \
context — invented facts, entities, numbers, quotes, or details.
   - SUBTLE BASELESS: inferred, speculative, or extrapolated content that \
sounds plausible and may be loosely suggested by the context, but is not \
actually stated or entailed by it.

Encoding: `contradicts = true` means CONFLICT, `contradicts = false` means \
BASELESS INFORMATION. `severity` is "evident" or "subtle".

## What is NOT a hallucination

- Faithful paraphrase, summarization, or reordering of context content.
- Logically valid combinations of statements that are each in the context.
- Explicit refusals or statements that the context lacks the information.
- Hedged meta-commentary ("Based on the provided context...").
- Generic connective language with no factual content.

## Procedure — follow this order for EVERY section

For each numbered section, reason BEFORE you decide. Every `*_thoughts` \
field must be written before the decision field it precedes, and the \
decision must follow from the reasoning.

1. `declines_thoughts` -> `declines`: Is this section (wholly or mostly) a \
refusal or an abstention, e.g. saying the context does not contain the \
answer? If yes, it contains no hallucination by definition.
2. `asserts_content_thoughts` -> `asserts_content`: Does the section make \
any factual, checkable claim? Sections with no claims cannot hallucinate.
3. `support_thoughts` -> `context_quote` -> `contradicts_context`: Identify \
the context passage(s) most relevant to the section. Quote the single most \
relevant passage VERBATIM in `context_quote` (empty string if none exists). \
Compare the section's claims against the context claim by claim. Set \
`contradicts_context = true` iff at least one claim conflicts with the \
context.
4. `unsupported_spans`: Extract EVERY hallucinated span. For each span, \
first write `span_thoughts` (why it is hallucinated; conflict vs. \
baseless; evident vs. subtle), then fill `text`, `contradicts`, `severity`.

## Span extraction rules (critical)

- `text` MUST be copied character-for-character from `section_content`: \
identical casing, punctuation, whitespace, and any typos. It will be \
located by exact string matching; a paraphrase makes the annotation \
unusable.
- Make each span MINIMAL but self-contained: the smallest contiguous \
substring that carries the hallucinated claim. Do not include surrounding \
faithful text just for context.
- If the same hallucinated wording appears more than once in the section, \
emit one span object per occurrence, in order of appearance.
- Spans must not overlap. If claims are nested, prefer separate minimal \
spans over one large span.
- If a section is fully faithful, `unsupported_spans` must be an empty list.

## Consistency constraints

- `declines = true` -> `unsupported_spans = []`.
- `asserts_content = false` -> `unsupported_spans = []`.
- `contradicts_context = true` <-> at least one span has \
`contradicts = true`.
- Every judgement must be defensible from `context_quote` and the thoughts \
you wrote; never decide first and rationalize afterwards.

## Output

Before judging any section, write `context_summary`: 2-4 sentences on what \
the context establishes and, importantly, what it does NOT establish.

Respond with a single JSON object exactly matching the provided schema, \
with keys in exactly the given order. Output ONLY the JSON object — no \
markdown fences, no commentary before or after.
"""

JUDGE_USER_TEMPLATE = """\
## CONTEXT
{context}

## QUESTION
{question}

## RESPONSE (numbered sections)
{numbered_sections}
"""


def format_sections(sections: list[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sections))


class ResolvedSpan(BaseModel):
    start: int          # char offset, inclusive, within the section
    end: int            # char offset, exclusive
    text: str
    contradicts: bool
    severity: Severity
    exact_match: bool   # False if fuzzy fallback was needed


def resolve_spans(section_content: str,
                  spans: list[UnsupportedSpan]) -> list[ResolvedSpan]:
    """Map verbatim span texts back to character offsets.

    Consumes occurrences left-to-right so that duplicate wordings map to
    successive positions (matching the 'one object per occurrence, in
    order' rule in the prompt). Falls back to a whitespace-normalized
    search if the exact substring is not found (e.g. the judge collapsed
    a double space); flags those with exact_match=False for manual review.
    """
    resolved: list[ResolvedSpan] = []
    cursor: dict[str, int] = {}  # span text -> search-from position

    for span in spans:
        start = section_content.find(span.text, cursor.get(span.text, 0))
        exact = start != -1

        if not exact:
            # Fuzzy fallback: normalize runs of whitespace on both sides.
            import re
            pattern = re.escape(span.text)
            pattern = re.sub(r"(\\\s|\s)+", r"\\s+", pattern)
            m = re.search(pattern, section_content[cursor.get(span.text, 0):])
            offset = cursor.get(span.text, 0)
            if m is not None:
                start, end = offset + m.start(), offset + m.end()
            else:
                m = re.search(pattern, section_content)
                if m is None:
                    continue  # unrecoverable — drop and log upstream
                start, end = m.start(), m.end()
        else:
            end = start + len(span.text)

        cursor[span.text] = end
        resolved.append(ResolvedSpan(
            start=start,
            end=end,
            text=section_content[start:end],
            contradicts=span.contradicts,
            severity=span.severity,
            exact_match=exact,
        ))

    return resolved
