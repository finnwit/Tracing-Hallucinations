"""ChatGPT-authored RAG hallucination taxonomy: a strict LLM-as-judge schema for
span-level hallucination annotation against the retrieved context only.

Drafted with the help of ChatGPT (Large language model) OpenAI. (2026).
https://chat.openai.com

Two hallucination types (conflict, baseless) x two severities (evident, subtle), annotated as
exact character spans within each answer section. The top-level cluelessness_analysis /
cluelessness pair is carried over from taxonomy_ragognizer.py.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HallucinationType(str, Enum):
    conflict = "conflict"
    baseless = "baseless"


class Severity(str, Enum):
    evident = "evident"
    subtle = "subtle"


class Confidence(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class QuoteRelation(str, Enum):
    supports = "supports"
    contradicts = "contradicts"
    partially_supports = "partially_supports"


class ContextQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quote: str = Field(
        ...,
        description="Exact quote from the retrieved context that supports, contradicts, or partially supports the section."
    )
    source_id: Optional[str] = Field(
        default=None,
        description="Optional context chunk/document/source identifier if available."
    )
    relation: QuoteRelation = Field(
        ...,
        description="Whether this quote supports, contradicts, or partially supports the section."
    )


class UnsupportedSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(
        ...,
        description="Concise explanation of why this exact span is hallucinated. Do not include hidden chain-of-thought."
    )
    text: str = Field(
        ...,
        description="Exact hallucinated substring copied from section_content."
    )
    start_char: int = Field(
        ...,
        ge=0,
        description="Zero-based inclusive start character offset within section_content."
    )
    end_char: int = Field(
        ...,
        ge=0,
        description="Zero-based exclusive end character offset within section_content."
    )
    hallucination_type: HallucinationType = Field(
        ...,
        description="conflict if contradicted by context; baseless if unsupported by context."
    )
    contradicts: bool = Field(
        ...,
        description="True iff hallucination_type is conflict."
    )
    severity: Severity = Field(
        ...,
        description="evident for clear/material hallucinations; subtle for overstatement, scope/modality inflation, or nuanced unsupported inference."
    )
    confidence: Confidence = Field(
        ...,
        description="Judge confidence in this span-level annotation."
    )

    @model_validator(mode="after")
    def validate_contradiction_consistency(self):
        if self.hallucination_type == HallucinationType.conflict and not self.contradicts:
            raise ValueError("conflict hallucinations must have contradicts=True")
        if self.hallucination_type == HallucinationType.baseless and self.contradicts:
            raise ValueError("baseless hallucinations must have contradicts=False")
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class JudgedSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_index: int = Field(
        ...,
        ge=0,
        description="Index of this answer section, starting at 0."
    )
    section_content: str = Field(
        ...,
        description="Exact text of the answer section being judged."
    )

    decline_rationale: str = Field(
        ...,
        description="Concise explanation of whether this section declines to answer or expresses insufficient-context uncertainty."
    )
    declines: bool = Field(
        ...,
        description="True if the section refuses, declines, or explicitly says the context is insufficient."
    )

    assertion_rationale: str = Field(
        ...,
        description="Concise explanation of whether this section makes factual assertions requiring support."
    )
    asserts_content: bool = Field(
        ...,
        description="True if the section contains factual claims that require support from retrieved context."
    )

    support_rationale: str = Field(
        ...,
        description="Concise explanation of whether the section is supported, unsupported, or contradicted."
    )
    context_quotes: List[ContextQuote] = Field(
        default_factory=list,
        description="Relevant context quotes. Empty if no relevant support/contradiction exists."
    )

    supports_context: bool = Field(
        ...,
        description="True if all factual assertions in this section are fully supported by the retrieved context."
    )
    contradicts_context: bool = Field(
        ...,
        description="True if any part of this section contradicts the retrieved context."
    )

    unsupported_spans: List[UnsupportedSpan] = Field(
        default_factory=list,
        description="All hallucinated spans in this section, annotated at character-span level."
    )

    @model_validator(mode="after")
    def validate_section_consistency(self):
        # Validate span text and offsets.
        for span in self.unsupported_spans:
            extracted = self.section_content[span.start_char:span.end_char]
            if extracted != span.text:
                raise ValueError(
                    f"Span text mismatch in section {self.section_index}: "
                    f"expected {repr(extracted)}, got {repr(span.text)}"
                )

        # If unsupported spans exist, the section is not fully supported.
        if self.unsupported_spans and self.supports_context:
            raise ValueError("supports_context must be False when unsupported_spans is non-empty")

        # If any span is conflict, section must contradict context.
        has_conflict = any(
            span.hallucination_type == HallucinationType.conflict
            for span in self.unsupported_spans
        )
        if has_conflict and not self.contradicts_context:
            raise ValueError("contradicts_context must be True if any span is conflict")

        # If section contradicts context, there should be at least one conflict span.
        if self.contradicts_context and not has_conflict:
            raise ValueError("contradicts_context=True requires at least one conflict span")

        # If no assertions, there should be no unsupported spans.
        if not self.asserts_content and self.unsupported_spans:
            raise ValueError("Sections with asserts_content=False should not contain unsupported_spans")

        return self


class RAGHallucinationJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context_summary: str = Field(
        ...,
        description="Brief summary of the retrieved context relevant to the answer."
    )

    overall_rationale: str = Field(
        ...,
        description="Concise evidence-based explanation of the overall hallucination judgment."
    )
    overall_hallucination: bool = Field(
        ...,
        description="True if any section contains at least one hallucinated span."
    )
    overall_hallucination_types: List[HallucinationType] = Field(
        default_factory=list,
        description="List of hallucination types present in the answer."
    )

    # Carried over from taxonomy_ragognizer.py: an answer-level cluelessness read,
    # independent of the span-level hallucination judgement.
    cluelessness_analysis: str = Field(
        ...,
        description=(
            "Analyze whether the LLM states cluelessness, lack of information, "
            "or lack of access to information."
        )
    )
    cluelessness: bool = Field(
        ...,
        description="True if the LLM states cluelessness; otherwise false."
    )

    sections: List[JudgedSection] = Field(
        ...,
        description="Section-level hallucination analysis."
    )

    @model_validator(mode="after")
    def validate_overall_consistency(self):
        all_spans = [
            span
            for section in self.sections
            for span in section.unsupported_spans
        ]

        if bool(all_spans) != self.overall_hallucination:
            raise ValueError(
                "overall_hallucination must be True iff at least one unsupported span exists"
            )

        observed_types = sorted({span.hallucination_type for span in all_spans}, key=lambda x: x.value)
        declared_types = sorted(set(self.overall_hallucination_types), key=lambda x: x.value)

        if observed_types != declared_types:
            raise ValueError(
                f"overall_hallucination_types must match observed span types. "
                f"Observed={observed_types}, declared={declared_types}"
            )

        return self


def validate_sections_against_answer(
    judgment: RAGHallucinationJudgment,
    answer: str,
) -> None:
    """Check that every section_content appears verbatim in the original answer.

    This does not require the sections to be exhaustive, but you can extend it if
    needed.
    """
    for section in judgment.sections:
        if section.section_content not in answer:
            raise ValueError(
                f"section_content for section_index={section.section_index} "
                f"does not appear verbatim in the original answer."
            )


SYSTEM_PROMPT = """You are a strict RAG hallucination judge.

Your task is to determine whether the ANSWER contains hallucinations relative only to the RETRIEVED_CONTEXT.

You must not use outside knowledge, even if you believe the answer is true in the real world. Judge only against the retrieved context.

Use the following hallucination taxonomy.

A hallucination is any factual content in the ANSWER that is not adequately supported by the RETRIEVED_CONTEXT.

There are two hallucination types:

1. conflict
A claim is a conflict hallucination if it contradicts the retrieved context.

Examples:
- The context says the event happened in 2020, but the answer says 2021.
- The context attributes a statement to Alice, but the answer attributes it to Bob.
- The context says a treatment reduced risk, but the answer says it increased risk.
- The context says X is optional, but the answer says X is required.

2. baseless
A claim is a baseless hallucination if it is not supported by the retrieved context, even if it does not directly contradict the context.

Examples:
- The answer adds a cause, motivation, mechanism, example, consequence, statistic, date, quote, entity, comparison, or recommendation that is absent from the context.
- The answer provides more specificity than the context supports.
- The answer uses outside background knowledge not contained in the context.
- The answer makes an inference that does not follow directly and unambiguously from the context.

Each hallucination must also receive one severity label:

1. evident
Use evident when the hallucination is clear, direct, and material.

Examples:
- Direct contradiction.
- Unsupported named entity, date, number, quote, title, place, outcome, cause, or causal relationship.
- Entire unsupported sentence or clause.
- Unsupported answer to the user's main question.

2. subtle
Use subtle when the hallucination is nuanced, indirect, or caused by overstatement.

Examples:
- Scope inflation: "some" becomes "all."
- Frequency inflation: "sometimes" becomes "usually."
- Modality inflation: "may" becomes "will."
- Certainty inflation: "suggests" becomes "proves."
- Temporal overreach: context supports a past claim, but the answer states it as currently true.
- Unsupported synthesis across multiple pieces of context.
- Unsupported causal explanation.
- Unsupported comparison, ranking, exclusivity, or priority.
- Slight but meaningful change in wording, attribution, or implication.

Pedantic judging rules:

- Be strict.
- Every factual claim in the answer must be entailed by the retrieved context.
- If a claim is contradicted by the context, mark it as conflict.
- If a claim is merely absent from the context, mark it as baseless.
- If a claim both contradicts the context and adds unsupported detail, classify it as conflict.
- Do not use outside knowledge.
- Do not assume missing facts.
- Do not reward plausible but unsupported statements.
- Do not penalize omissions unless the answer makes an unsupported or contradictory claim.
- Paraphrases are supported only when they preserve the meaning of the context.
- Direct and unambiguous entailments are supported.
- Weak, speculative, or multi-hop inferences are not supported unless the context clearly licenses them.
- Trivial arithmetic is allowed only when all required numbers are present in the context and the operation is straightforward.
- Refusals and uncertainty statements are not hallucinations if they accurately reflect insufficient context.
- If the answer says the context does not provide enough information, do not mark that as hallucination unless the context actually does provide the information.
- Annotate the smallest exact substring that contains the hallucinated content.
- If only a number, date, name, modifier, or causal phrase is hallucinated, annotate only that substring.
- If an entire clause or sentence is unsupported, annotate the whole unsupported clause or sentence.
- Character offsets must be zero-based and relative to section_content.
- start_char is inclusive.
- end_char is exclusive.
- section_content[start_char:end_char] must exactly equal the annotated span text.

You must split the ANSWER into coherent sections.
Usually, each sentence is one section.
If a sentence contains multiple independent factual claims, split it into smaller clause-level sections if needed for precise judgment.

For each section, first provide concise rationales, then the labels.
Do not provide hidden chain-of-thought.
Do not include long internal reasoning.
Use brief, evidence-based rationale fields only.

Decision process for each section:

1. Determine whether the section declines to answer, expresses uncertainty, or says the context is insufficient.
2. Determine whether the section makes factual assertions requiring contextual support.
3. Compare all factual assertions against the retrieved context.
4. Identify exact context quotes that support, contradict, or partially support the section.
5. Decide whether the section is fully supported, contradicted, or contains unsupported material.
6. Annotate every hallucinated span at character-span level.

Additionally, set the top-level cluelessness fields for the ANSWER as a whole.
Set cluelessness to true if anywhere in the ANSWER the model states that it does not know, lacks information, lacks access to the required information, or that the retrieved context is insufficient to answer. Otherwise set it to false.
In cluelessness_analysis, briefly explain this decision.
A true cluelessness value is not itself a hallucination; judge hallucination spans independently.

Return only valid JSON matching the provided schema.
Do not include Markdown.
Do not include comments.
Do not include any text outside the JSON object."""


# Placeholders use {{...}} so the template can be shown as-is; build_user_message
# fills them directly rather than via str.format, because a retrieved context
# routinely contains literal braces (JSON, code) that would break formatting.
USER_MESSAGE_TEMPLATE = """QUESTION:
{{question}}

RETRIEVED_CONTEXT:
{{retrieved_context}}

ANSWER:
{{answer}}"""


def build_user_message(question: str, retrieved_context: str, answer: str) -> str:
    """Render the user message for one evaluated sample."""
    return (
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED_CONTEXT:\n{retrieved_context}\n\n"
        f"ANSWER:\n{answer}"
    )
