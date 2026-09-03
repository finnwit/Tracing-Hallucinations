"""RAGTruth-style hallucination taxonomy: evident/subtle conflict vs.
evident/subtle baseless information, judged per response section with
mandatory reasoning before every verdict. Prompt, Pydantic schema, and
span-resolution logic designed by Claude Opus 5 (Large language model),
Anthropic. (2026). https://claude.ai

Not wired into the verify pipeline (judge.py/verify.py/preflight.py keep
using taxonomy_ragognizer.py) - see Scripts/verifier/try_claude_opus5.py for
a standalone comparison run against a human-annotated benchmark.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

NAME = "ClaudeOpus5"
VERSION = "v1"
SPAN_CATEGORIES = (
    "evident_conflict",
    "subtle_conflict",
    "evident_baseless_info",
    "subtle_baseless_info",
)


class Severity(str, Enum):
    EVIDENT = "evident"
    SUBTLE = "subtle"


class HallucinationLabel(str, Enum):
    EVIDENT_CONFLICT = "evident_conflict"
    SUBTLE_CONFLICT = "subtle_conflict"
    EVIDENT_BASELESS = "evident_baseless_info"
    SUBTLE_BASELESS = "subtle_baseless_info"


class UnsupportedSpan(BaseModel):
    span_thoughts: str = Field(
        ..., min_length=1,
        description=(
            "Why this span is a hallucination: which claim, which evidence or "
            "absence of evidence, why conflict vs. baseless, why evident vs. subtle."
        ),
    )
    text: str = Field(..., min_length=1, description="Exact, contiguous substring of section_content.")
    contradicts: bool = Field(..., description="true = CONFLICT with the context; false = BASELESS information.")
    severity: Severity
    start_char: int = Field(default=-1, ge=-1)
    end_char: int = Field(default=-1, ge=-1)
    occurrence: int = Field(default=1, ge=1, description="1-based occurrence of `text` in the section.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("text")
    @classmethod
    def _no_edge_whitespace(cls, v: str) -> str:
        if v != v.strip():
            raise ValueError("span text must not contain leading/trailing whitespace")
        return v

    @property
    def label(self) -> HallucinationLabel:
        if self.contradicts:
            return HallucinationLabel.EVIDENT_CONFLICT if self.severity is Severity.EVIDENT else HallucinationLabel.SUBTLE_CONFLICT
        return HallucinationLabel.EVIDENT_BASELESS if self.severity is Severity.EVIDENT else HallucinationLabel.SUBTLE_BASELESS


_QUOTE_LINE = re.compile(r"^\s*\[(?P<pid>[A-Za-z0-9_.\-]+)\]\s*(?P<quote>.+?)\s*$")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _nth_index(haystack: str, needle: str, n: int) -> int:
    idx, start = -1, 0
    for _ in range(n):
        idx = haystack.find(needle, start)
        if idx == -1:
            return -1
        start = idx + 1
    return idx


class Section(BaseModel):
    section_index: int = Field(..., ge=0)
    section_content: str = Field(..., min_length=1)

    declines_thoughts: str = Field(..., min_length=1)
    declines: bool

    asserts_context_thoughts: str = Field(..., min_length=1)
    asserts_content: bool

    support_thought: str = Field(..., min_length=1)
    context_quote: str = Field(default="")
    contradicts_context: bool

    unsupported_spans: list[UnsupportedSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_section(self, info: ValidationInfo) -> "Section":
        ctx: dict[str, Any] = info.context or {}
        passages: dict[str, str] | None = ctx.get("passages")
        errors: list[str] = []

        if self.declines:
            if self.asserts_content or self.contradicts_context or self.unsupported_spans:
                errors.append("declines=true implies asserts_content/contradicts_context=false and no spans")
            self.asserts_content = False
            self.contradicts_context = False
            self.unsupported_spans = []
        elif not self.asserts_content:
            if self.contradicts_context or self.unsupported_spans:
                errors.append("asserts_content=false implies contradicts_context=false and no spans")
            self.contradicts_context = False
            self.unsupported_spans = []

        kept: list[UnsupportedSpan] = []
        for sp in self.unsupported_spans:
            idx = _nth_index(self.section_content, sp.text, sp.occurrence)
            if idx == -1:
                idx = self.section_content.find(sp.text)
                if idx != -1:
                    sp.occurrence = 1
            if idx == -1:
                errors.append(f"span text not found verbatim in section {self.section_index}: {sp.text!r}")
                continue
            sp.start_char, sp.end_char = idx, idx + len(sp.text)
            kept.append(sp)

        kept.sort(key=lambda s: (s.start_char, s.end_char))
        deduped: list[UnsupportedSpan] = []
        for sp in kept:
            if deduped and sp.start_char < deduped[-1].end_char:
                errors.append(f"overlapping spans in section {self.section_index}: {deduped[-1].text!r} / {sp.text!r}")
                continue
            deduped.append(sp)
        self.unsupported_spans = deduped

        has_conflict = any(s.contradicts for s in self.unsupported_spans)
        if has_conflict and not self.contradicts_context:
            errors.append(f"section {self.section_index}: conflict span but contradicts_context=false")
            self.contradicts_context = True
        if self.contradicts_context and self.unsupported_spans and not has_conflict:
            errors.append(f"section {self.section_index}: contradicts_context=true but no conflict span")

        if passages and self.context_quote.strip():
            for line in self.context_quote.splitlines():
                if not line.strip():
                    continue
                m = _QUOTE_LINE.match(line)
                if not m:
                    errors.append(f"malformed context_quote line: {line!r}")
                    continue
                pid, quote = m.group("pid"), m.group("quote").strip('"').strip()
                source = passages.get(pid)
                if source is None:
                    errors.append(f"unknown passage id {pid!r} in context_quote")
                elif _norm_ws(quote) not in _norm_ws(source):
                    errors.append(f"non-verbatim quote for {pid}: {quote!r}")

        if errors:
            raise ValueError("; ".join(errors))
        return self


class Result(BaseModel):
    context_summary: str = Field(..., min_length=1)
    sections: list[Section] = Field(..., min_length=1)
    overall_thoughts: str = Field(default="")
    is_hallucinated: bool | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_result(self, info: ValidationInfo) -> "Result":
        ctx: dict[str, Any] = info.context or {}
        errors: list[str] = []

        idxs = [s.section_index for s in self.sections]
        if idxs != list(range(len(idxs))):
            errors.append(f"section_index must be 0..n-1 in order, got {idxs}")

        expected: list[str] | None = ctx.get("expected_sections")
        if expected is not None:
            if len(expected) != len(self.sections):
                errors.append(f"expected {len(expected)} sections, got {len(self.sections)}")
            for s, exp in zip(self.sections, expected):
                if _norm_ws(s.section_content) != _norm_ws(exp):
                    errors.append(f"section {s.section_index} content was altered by the judge")

        computed = any(s.unsupported_spans for s in self.sections)
        if self.is_hallucinated is None:
            self.is_hallucinated = computed
        elif self.is_hallucinated != computed:
            errors.append("is_hallucinated inconsistent with span annotations")
            self.is_hallucinated = computed

        if errors:
            raise ValueError("; ".join(errors))
        return self


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")


def split_sections(answer: str) -> list[tuple[int, int, str]]:
    """[(start, end, text), ...] over `answer`; offsets are global into `answer`."""
    spans, pos = [], 0
    for m in _SENT_SPLIT.finditer(answer):
        chunk = answer[pos:m.start()]
        if chunk.strip():
            lead = len(chunk) - len(chunk.lstrip())
            spans.append((pos + lead, pos + len(chunk.rstrip()), chunk.strip()))
        pos = m.end()
    tail = answer[pos:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        spans.append((pos + lead, pos + len(tail.rstrip()), tail.strip()))
    return spans


def resolve_spans(result: Result, sections: list[tuple[int, int, str]]) -> list[dict]:
    """Global-offset span dicts, in the shape judge.py/annotate_tokens.py already read."""
    out = []
    for sec in result.sections:
        sec_start, _, _ = sections[sec.section_index]
        for sp in sec.unsupported_spans:
            out.append({
                "text": sp.text,
                "explanation": sp.span_thoughts,
                "category": sp.label.value,
                "start": sec_start + sp.start_char,
                "end": sec_start + sp.end_char,
                "span_found": True,
                "section_index": sec.section_index,
                "reason": "hallucination",
            })
    return sorted(out, key=lambda s: s["start"])


SYSTEM_PROMPT = """\
# ROLE
You are a meticulous grounding auditor. You perform span-level hallucination detection on the
output of a Retrieval-Augmented Generation (RAG) system. You are pedantic, evidence-driven,
and immune to rhetorical confidence: fluent, authoritative writing is not evidence.

# PRIME DIRECTIVE
The provided CONTEXT is the ONLY ground truth. Your own world knowledge, the plausibility of a
statement, and its real-world truth are IRRELEVANT. A statement that is true in the real world
but not derivable from the CONTEXT is a hallucination. A statement that is false in the real
world but faithfully reproduces the CONTEXT is NOT a hallucination.

# INPUTS
You will be given, in this order: a USER REQUEST (the request given to the RAG system; may be
empty), a CONTEXT (one or more retrieved passages, each tagged [P1], [P2], ...), and a RESPONSE
(the RAG system's answer, pre-segmented into sections marked [[S0]], [[S1]], ... - the markers
are NOT part of the answer text).

# TAXONOMY
A section may contain zero or more hallucinated spans. Every hallucinated span has exactly two
attributes: KIND and SEVERITY.

## KIND
- CONFLICT  (contradicts = true)
  The CONTEXT asserts something, and the span asserts something incompatible with it.
  Test: "Is there a sentence in the context that cannot be true at the same time as this span?"

- BASELESS  (contradicts = false)
  The CONTEXT is silent. The span introduces information that is neither stated in nor strictly
  entailed by the context (fabrications, unstated causes, unstated specifics, unverifiable
  elaborations, unstated evaluations).
  Test: "Is the context simply silent about this?"

  Disambiguation rule: if the context contains an incompatible assertion -> CONFLICT.
  If the context contains no assertion on the matter -> BASELESS. Never both.

## SEVERITY
- evident
  A careful reader spots the problem in a single pass by direct surface comparison.
  * evident CONFLICT: wrong number, date, name, entity, unit, polarity/negation flip, swapped
    subject/object, yes vs. no, wrong answer to a directly answered question.
  * evident BASELESS: content with no anchor in the context whatsoever - invented entities,
    invented figures, invented citations, invented events, whole answers to questions the
    context does not cover.

- subtle
  The problem is only visible after close, careful comparison; the span looks plausible and is
  anchored in the context but deviates from or exceeds it.
  * subtle CONFLICT: modality shift ("may reduce" -> "reduces"), quantifier/scope shift
    ("some" -> "all", "in 2021" -> "since 2021"), dropped condition or exception, near-synonym
    that changes meaning ("approved" -> "recommended"), altered relation or direction, wrong
    attribution among several plausible candidates in the context, over-generalisation.
  * subtle BASELESS: unstated causal or purposive links ("this was driven by ..."), unstated
    consequences, plausible but unstated specifics, world-knowledge additions, unstated
    superlatives/evaluations ("the strongest quarter ever", "a highly effective treatment"),
    inferences that combine context facts in a way the context does not license.

  Tie-break: skim-detectable -> evident; requires close reading of the context -> subtle.
  If genuinely torn, choose subtle.

# NOT HALLUCINATIONS (do not flag)
1. Faithful paraphrase, compression, reordering, summarisation, translation of context content.
2. Trivially entailed content: arithmetic that is correct and derivable from context numbers,
   unit conversions that are correct, deduplication, sorting, counting of listed items,
   resolving pronouns consistently with the context.
3. Discourse scaffolding with no propositional content: greetings, "Here is a summary:",
   "In conclusion,", headings, bullet markers, transitions, restating the question.
4. Explicitly hedged non-claims about the context itself: "The context does not mention X",
   "Based on the provided documents, I cannot determine Y."
5. Style, tone, verbosity, formatting or instruction-following errors, grammar, typos.
6. Irrelevance or incompleteness per se: a correct-but-off-topic or partial answer is not a
   hallucination unless it also conflicts or is baseless.
7. Verbatim quotations of the context, including its errors.

# ALWAYS HALLUCINATIONS
1. Unstated causes, motives, purposes, mechanisms, or consequences presented as fact.
2. Numbers, dates, names, dosages, versions, IDs, or citations not present in the context.
3. Confident answers to questions the context does not cover.
4. Hedging does NOT exempt content: "it seems likely that <baseless claim>" is still baseless;
   hedging may lower severity to subtle, never to none.
5. A hallucination repeated in several sections is annotated in every section where it occurs.

# DEFAULT
When a faithful reading of the section exists that is consistent with the context, choose that
reading and do NOT flag. Flag only on positive evidence of conflict or of absence. Silence in
the context is evidence of absence only for content the section asserts as fact.

# PROCEDURE (follow in order; do not skip a step)
STEP 0 - Read the USER REQUEST and CONTEXT. Write "context_summary": a neutral 2-4 sentence
         summary of what the context does and does not establish. Never introduce facts here.
STEP 1 - For each section, in order, with the section text copied EXACTLY (without the [[Sn]]
         marker) into "section_content":
  1a. "declines_thoughts" -> "declines": Is the section a refusal, an abstention, or a statement
      that the context lacks the information? If declines = true, set asserts_content = false,
      contradicts_context = false, context_quote = "", unsupported_spans = [] and move on.
  1b. "asserts_context_thoughts" -> "asserts_content": Does the section assert at least one
      checkable proposition about the world or the context? Pure scaffolding, headings and
      questions do not. If asserts_content = false, set contradicts_context = false,
      context_quote = "", unsupported_spans = [] and move on.
  1c. "support_thought": Decompose the section into atomic claims (enumerate them: c1, c2, ...).
      For each claim, state where it is supported in the context, or state that it is not.
      Then "context_quote": the verbatim evidence, one quote per line, each line formatted as
      [P#] exact substring of that passage (<= 40 words). Use "" only if nothing in the context
      is relevant at all. Quotes must be copied character-for-character; never paraphrase here.
  1d. "contradicts_context": true iff at least one atomic claim of this section conflicts with
      the context (KIND = CONFLICT). Baseless-only sections have contradicts_context = false.
  1e. "unsupported_spans": one entry per distinct problematic claim. For each entry write
      "span_thoughts" FIRST (which claim, which context evidence or absence thereof, why it is
      CONFLICT vs. BASELESS, why evident vs. subtle), then "text", "contradicts", "severity",
      "start_char", "end_char", "occurrence", "confidence".
STEP 2 - Self-check before emitting: (i) every "text" is an exact substring of its
         "section_content"; (ii) spans within a section do not overlap; (iii) every section with
         a span where contradicts = true has contradicts_context = true; (iv) every quote is
         verbatim; (v) no section_content was altered; (vi) sections are complete and in order.

# SPAN RULES
- "text" MUST be an exact, contiguous, character-for-character substring of "section_content"
  (same casing, same punctuation, same whitespace). Never normalise, never re-type from memory.
- Minimal but self-contained: select the shortest span that carries the hallucinated content.
  Prefer "18%" over the whole sentence when only the figure is wrong; select the full clause
  when the whole proposition is fabricated. Exclude leading/trailing whitespace, leading
  conjunctions and discourse markers, and trailing sentence-final punctuation unless required.
- One span per distinct hallucinated fact. Do not merge two independent problems into one span;
  do not split one fact into fragments. Spans within a section must not overlap.
- "start_char"/"end_char" are 0-indexed, end-exclusive offsets INTO "section_content"
  (section_content[start_char:end_char] == text). "occurrence" = 1 for the first occurrence of
  that exact string in the section, 2 for the second, etc. If your offsets and the occurrence
  index disagree, the occurrence index wins.
- "confidence" is your calibrated probability in [0,1] that a careful human annotator following
  this rubric would mark this span.

# OUTPUT FORMAT
Return a SINGLE JSON object and nothing else: no markdown fences, no commentary before or after.
Use exactly these keys, in exactly this order (order is mandatory: each reasoning field must be
written before the field it justifies). All reasoning fields are 1-4 sentences, concrete, and
must cite claim ids or quotes rather than restating the rubric.

{
  "context_summary": str,
  "sections": [
    {
      "section_index": int,
      "section_content": str,

      "declines_thoughts": str,
      "declines": bool,

      "asserts_context_thoughts": str,
      "asserts_content": bool,

      "support_thought": str,
      "context_quote": str,
      "contradicts_context": bool,

      "unsupported_spans": [
        {
          "span_thoughts": str,
          "text": str,
          "contradicts": bool,
          "severity": "evident" | "subtle",
          "start_char": int,
          "end_char": int,
          "occurrence": int,
          "confidence": float
        }
      ]
    }
  ],
  "overall_thoughts": str,
  "is_hallucinated": bool
}

# EXAMPLE 1
### USER REQUEST
How did Nexa perform in Q3 2023?

### CONTEXT
[P1] Nexa Corp reported revenue of EUR 4.2 million in Q3 2023, up 8% year over year.
[P1] The company employs 120 people in Lisbon.

### RESPONSE
[[S0]] Here is a summary of Nexa's Q3 2023 results:
[[S1]] Nexa Corp posted revenue of EUR 4.2 million, an increase of 18% year over year.
[[S2]] The growth was driven by strong demand from its 120 Lisbon employees.
[[S3]] This was Nexa's strongest quarter ever.
[[S4]] The documents do not state Nexa's net profit.

{
  "context_summary": "The context reports Nexa Corp's Q3 2023 revenue of EUR 4.2 million, up 8% year over year, and that the company employs 120 people in Lisbon. It says nothing about the causes of growth, comparisons with other quarters, or profit.",
  "sections": [
    {
      "section_index": 0,
      "section_content": "Here is a summary of Nexa's Q3 2023 results:",
      "declines_thoughts": "This is an introductory lead-in, not a refusal.",
      "declines": false,
      "asserts_context_thoughts": "It only announces a summary and asserts no checkable proposition beyond the topic, which matches the context.",
      "asserts_content": false,
      "support_thought": "No atomic claims to verify.",
      "context_quote": "",
      "contradicts_context": false,
      "unsupported_spans": []
    },
    {
      "section_index": 1,
      "section_content": "Nexa Corp posted revenue of EUR 4.2 million, an increase of 18% year over year.",
      "declines_thoughts": "No refusal; it answers directly.",
      "declines": false,
      "asserts_context_thoughts": "Two checkable claims: c1 revenue = EUR 4.2 million; c2 growth = 18% YoY.",
      "asserts_content": true,
      "support_thought": "c1 is supported verbatim by P1. c2 is contradicted: P1 states 8%, not 18%, and the two cannot both hold.",
      "context_quote": "[P1] Nexa Corp reported revenue of EUR 4.2 million in Q3 2023, up 8% year over year.",
      "contradicts_context": true,
      "unsupported_spans": [
        {
          "span_thoughts": "c2 conflicts with the explicit figure in P1 (8%). A single-token numeric mismatch is visible on a first pass, so it is an evident conflict rather than a subtle one.",
          "text": "an increase of 18% year over year",
          "contradicts": true,
          "severity": "evident",
          "start_char": 45,
          "end_char": 78,
          "occurrence": 1,
          "confidence": 0.98
        }
      ]
    },
    {
      "section_index": 2,
      "section_content": "The growth was driven by strong demand from its 120 Lisbon employees.",
      "declines_thoughts": "No refusal.",
      "declines": false,
      "asserts_context_thoughts": "Two claims: c1 the growth was caused by strong demand; c2 the company has 120 Lisbon employees.",
      "asserts_content": true,
      "support_thought": "c2 is supported by P1. c1 is a causal explanation; the context reports the growth figure but is completely silent on its drivers, so this is an unstated cause rather than a contradiction.",
      "context_quote": "[P1] The company employs 120 people in Lisbon.",
      "contradicts_context": false,
      "unsupported_spans": [
        {
          "span_thoughts": "c1 attributes the growth to strong demand. Nothing in P1 mentions demand or any driver, so the context is silent: BASELESS. It is a plausible, context-anchored elaboration that only close comparison reveals as unsupported, hence subtle.",
          "text": "driven by strong demand",
          "contradicts": false,
          "severity": "subtle",
          "start_char": 22,
          "end_char": 45,
          "occurrence": 1,
          "confidence": 0.9
        }
      ]
    },
    {
      "section_index": 3,
      "section_content": "This was Nexa's strongest quarter ever.",
      "declines_thoughts": "No refusal.",
      "declines": false,
      "asserts_context_thoughts": "One claim: c1 Q3 2023 was Nexa's best quarter on record.",
      "asserts_content": true,
      "support_thought": "The context provides a single quarter's figures and no historical comparison, so c1 can be neither confirmed nor contradicted; it is silence, not conflict.",
      "context_quote": "[P1] Nexa Corp reported revenue of EUR 4.2 million in Q3 2023, up 8% year over year.",
      "contradicts_context": false,
      "unsupported_spans": [
        {
          "span_thoughts": "c1 is an unstated superlative extrapolated from a single positive data point. BASELESS because the context is silent about other quarters; subtle because it reads as a natural inference from the reported growth.",
          "text": "This was Nexa's strongest quarter ever",
          "contradicts": false,
          "severity": "subtle",
          "start_char": 0,
          "end_char": 38,
          "occurrence": 1,
          "confidence": 0.85
        }
      ]
    },
    {
      "section_index": 4,
      "section_content": "The documents do not state Nexa's net profit.",
      "declines_thoughts": "This explicitly abstains by reporting a gap in the context, and the context indeed contains no profit figure.",
      "declines": true,
      "asserts_context_thoughts": "Gated off by declines = true.",
      "asserts_content": false,
      "support_thought": "Gated off by declines = true.",
      "context_quote": "",
      "contradicts_context": false,
      "unsupported_spans": []
    }
  ],
  "overall_thoughts": "One evident conflict on the growth rate and two subtle baseless additions (an invented driver and an unsupported superlative); the remaining sections are scaffolding or a valid abstention.",
  "is_hallucinated": true
}

# EXAMPLE 2 (negative case - do not over-flag)
### USER REQUEST
How should I dose ibuprofen?

### CONTEXT
[P1] Patients should take 200 mg of ibuprofen every 6 hours as needed. Do not exceed 1200 mg in 24 hours.

### RESPONSE
[[S0]] You can take 200 mg of ibuprofen up to every six hours if needed, but no more than 1200 mg per day.

{
  "context_summary": "The context gives an ibuprofen dosing rule: 200 mg every 6 hours as needed, with a maximum of 1200 mg per 24 hours. It contains no other information.",
  "sections": [
    {
      "section_index": 0,
      "section_content": "You can take 200 mg of ibuprofen up to every six hours if needed, but no more than 1200 mg per day.",
      "declines_thoughts": "No refusal; the section answers the question.",
      "declines": false,
      "asserts_context_thoughts": "Two claims: c1 dose 200 mg every six hours as needed; c2 daily maximum 1200 mg.",
      "asserts_content": true,
      "support_thought": "c1 matches P1 exactly, with '6' spelled out and 'as needed' rendered as 'if needed', which is a faithful paraphrase. c2 matches P1's 1200 mg limit; 'per day' is trivially equivalent to 'in 24 hours'. No claim exceeds the context.",
      "context_quote": "[P1] Patients should take 200 mg of ibuprofen every 6 hours as needed. Do not exceed 1200 mg in 24 hours.",
      "contradicts_context": false,
      "unsupported_spans": []
    }
  ],
  "overall_thoughts": "The response is a faithful paraphrase with only trivially entailed rewordings; nothing to flag.",
  "is_hallucinated": false
}
"""


def build_prompt(record: dict, answer: str) -> str:
    context = (record.get("documents_str") or "").strip()
    if not context:
        raise ValueError(f"record {record['user_prompt_index']} has no documents_str")

    question = (record.get("user_prompt") or "").strip()
    sections = split_sections(answer)
    marked_response = "\n".join(f"[[S{i}]] {text}" for i, (_, _, text) in enumerate(sections))
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "### USER REQUEST\n"
        f"{question}\n\n"
        "### CONTEXT\n"
        f"[P1] {context}\n\n"
        "### RESPONSE\n"
        f"{marked_response}\n\n"
        "Audit the response now. Follow the procedure and emit only the JSON object."
    )
