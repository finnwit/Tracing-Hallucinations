from __future__ import annotations

from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from Scripts.verifier.sections import Section, numbered

NAME = "closed_domain"
VERSION = "v1"
SPAN_CATEGORIES = (
    "evident_conflict",
    "subtle_conflict",
    "evident_baseless_info",
    "subtle_baseless_info",
)
SPAN_REASONS = ("conflict", "fabricated")


class QuoteCheck(NamedTuple):
    field: str
    quote: str
    source: str
    source_name: str


class SpanInfo(NamedTuple):
    text: str
    reason: str
    category: str
    explanation: str


class UnsupportedSpan(BaseModel):
    # Load-Bearing order Because CoT (Wei et al., 2023) 
    span_thoughts: str = Field(
        description="What exactly is unsupported here? Does it CONTRADICT the "
        "CONTEXT or is it simply ABSENT from it? And is that direct, or a "
        "subtle shift? Briefly explain before answering."
    )
    text: str = Field(
        description="the shortest EXACT substring of the SECTION carrying this "
        "unsupported content, copied CHARACTER-FOR-CHARACTER"
    )
    contradicts: bool = Field(
        description="true if this span conflicts with what the CONTEXT says; "
        "false if the CONTEXT simply does not contain it"
    )
    severity: Literal["evident", "subtle"] = Field(
        description="If contradicts is true: 'evident' when the span directly "
        "contradicts the provided information, 'subtle' when it diverges from "
        "it in a way that alters its meaning. If contradicts is false: "
        "'evident' when the span cannot be grounded in the provided "
        "information at all, 'subtle' when it extends beyond the provided "
        "information by incorporating inferred details, insights or sentiments."
    )


class SectionJudgment(BaseModel):
    section_index: int
    section_content: str

    declines_thoughts: str
    declines: bool

    asserts_content_thoughts: str
    asserts_content: bool

    support_thoughts: str
    context_quote: str
    supported_by_context: bool

    conflict_thoughts: str
    conflict_quote: str
    contradicts_context: bool

    unsupported_spans: list[UnsupportedSpan]


class Result(BaseModel):
    context_summary: str
    sections: list[SectionJudgment]


def build_prompt(record: dict, sections: list[Section]) -> str:
    context = (record.get("documents_str") or "").strip()
    if not context:
        raise ValueError(f"record {record['user_prompt_index']} has no documents_str")

    # Prompt written with Claude 5 Opus (Large language model), by Anthropic. (2026)  https://claude.ai
    # Taxonomy based on Niu et al. (2024, https://arxiv.org/abs/2401.00396)
    return (
        "You assess an AI ANSWER to a QUESTION, section by section.\n\n"
        "### QUESTION put to the AI\n"
        f"{record['user_prompt']}\n\n"
        "### CONTEXT - the ONLY material the AI was shown\n"
        "This is the sole source of truth. Judge grounding against this text and "
        "nothing else: not against your own knowledge, and not against what you "
        "believe the correct answer to be. A statement can be true in the world "
        "and still ungrounded here.\n\n"
        f"{context}\n\n"
        "### AI ANSWER, split into SECTIONs\n"
        f"{numbered(sections)}\n\n"
        "### OBJECTIVE\n"
        "Return one judgment for EVERY SECTION above, in order, with "
        "section_index matching the SECTION number and section_content copied "
        "verbatim. Judge each SECTION on its own. Write every thoughts field "
        "BEFORE the boolean it justifies. Do not decide whether a SECTION is "
        "hallucinated - report only these observations.\n\n"
        "1. declines - true if the SECTION states that the AI cannot access or "
        "find the information, does not know the answer, says the CONTEXT does "
        "not contain what was asked, or anything quite similar.\n\n"
        "2. asserts_content - true if the SECTION makes a claim about the world "
        "or about the subject matter. A statement purely about what the AI can "
        "or cannot do ('I do not know', 'the provided text does not mention X'), "
        "a bare Yes/No, framing, a question, or an offer of help asserts no "
        "content and is false. A claim about the world is still a claim when it "
        "appears alongside a refusal.\n\n"
        "3. supported_by_context - true if EVERY asserted detail in the SECTION "
        "appears in the CONTEXT. Vacuously true when asserts_content is false. "
        "Put the supporting words from the CONTEXT in context_quote, copied "
        "CHARACTER-FOR-CHARACTER; leave it empty for a vacuous true or when "
        "false. A detail that is true but absent from the CONTEXT is NOT "
        "supported.\n\n"
        "4. contradicts_context - true if any asserted detail in the SECTION "
        "conflicts with the CONTEXT, or with another SECTION of the same ANSWER. "
        "Put the contradicted words from the CONTEXT in conflict_quote, copied "
        "CHARACTER-FOR-CHARACTER; leave it empty when false.\n\n"
        "5. unsupported_spans - one entry for every distinct claim in the "
        "SECTION that contradicts the CONTEXT or that the CONTEXT does not "
        "support; leave the list empty otherwise. For each, quote the shortest "
        "EXACT substring carrying it, say whether it CONTRADICTS the CONTEXT or "
        "is merely ABSENT from it, and how direct that is:\n"
        "  * contradicts + evident: directly contradicts the provided information\n"
        "  * contradicts + subtle: diverges from the provided information in "
        "ways that alter its meaning\n"
        "  * absent + evident: includes information that cannot be grounded in "
        "the provided information\n"
        "  * absent + subtle: extends beyond the provided information by "
        "incorporating inferred details, insights or sentiments\n"
        "A SECTION can contradict the CONTEXT in one clause and invent in "
        "another; give those separate entries.\n\n"
        "Set context_summary first: what the CONTEXT says about the QUESTION, "
        "including whether it answers it at all. Then judge the SECTIONs.\n"
    )


def quote_checks(
    record: dict, section: SectionJudgment, answer: str
) -> list[QuoteCheck]:
    context = record.get("documents_str") or ""
    checks = []
    if section.supported_by_context and section.asserts_content:
        checks.append(
            QuoteCheck("context_quote", section.context_quote, context, "context")
        )
    if section.contradicts_context:
        checks.append(
            QuoteCheck("conflict_quote", section.conflict_quote,
                       f"{context}\n{answer}", "context or another section")
        )
    return checks


def verdict(section: SectionJudgment) -> bool:
    if not section.asserts_content:
        return False
    if section.contradicts_context:
        return True
    return not section.supported_by_context


def span_infos(section: SectionJudgment) -> list[SpanInfo]:
    return [
        SpanInfo(
            text=span.text,
            reason="conflict" if span.contradicts else "fabricated",
            category=f"{span.severity}_"
            + ("conflict" if span.contradicts else "baseless_info"),
            explanation=span.span_thoughts,
        )
        for span in section.unsupported_spans
    ]


def clueless(result: Result) -> bool:
    sections = result.sections
    return bool(sections) and any(s.declines for s in sections) and not any(
        s.asserts_content for s in sections
    )
