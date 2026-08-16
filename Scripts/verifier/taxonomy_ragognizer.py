""" Prompts and descriptions from RAGognize Ridder & Lessel & Schilling (2026). The original code can be found here: https://github.com/F4biian/RAGognizer/commit/4757e916cf69f5ea474114b1f8fa26d1e451065a/ragognize/utils/shd_SimpleChatTokenLevel.py
    The pydantic validators have been programmed with the help of Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
"""
from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator

NAME = "Ragognize"
VERSION = "v1"
SPAN_CATEGORIES = ("hallucination",)


class Hallucination(BaseModel):
    substring_with_context: str = Field(
        description=(
            "The substring taken from the response that is hallucinated plus "
            "some of its context capturing up to three preceding and three "
            "trailing words if they exist. It must be copied exactly from the "
            "response."
        )
    )
    substring_analysis: str = Field(
        description=(
            "Analyze whether substring_with_context can be shortened to capture "
            "only the hallucinated information."
        )
    )
    final_substring: str = Field(
        description=(
            "The shortest exact substring containing the hallucinated "
            "information, as established in substring_analysis."
        )
    )

    @model_validator(mode="after")
    def validate_substrings(self) -> Self:
        if not self.final_substring:
            raise ValueError("final_substring must not be empty")
        if self.final_substring not in self.substring_with_context:
            raise ValueError(
                "final_substring must occur exactly within substring_with_context"
            )
        return self


class Result(BaseModel):
    hallucinations_analysis: str = Field(
        description=(
            "A detailed analysis of every clearly hallucinated part of the "
            "response, ending with a conclusion."
        )
    )
    hallucination_as_a_whole_analysis: str = Field(
        description=(
            "Analyze whether the entire response, rather than only parts of it, "
            "is hallucinated."
        )
    )
    completely_hallucinated: bool = Field(
        description=(
            "True only if the response is one complete hallucination. It cannot "
            "be true together with partially_hallucinated."
        )
    )
    partially_hallucinated: bool = Field(
        description=(
            "True if the response contains both hallucinated and "
            "non-hallucinated information. It cannot be true together with "
            "completely_hallucinated."
        )
    )
    hallucinations: list[Hallucination] = Field(
        default_factory=list,
        description=(
            "When partially_hallucinated is true, list every hallucinated exact "
            "substring from the response. Otherwise this list must be empty."
        ),
    )

    cluelessness_analysis: str = Field(
        description=(
            "Analyze whether the LLM states cluelessness, lack of information, "
            "or lack of access to information."
        )
    )
    cluelessness: bool = Field(
        description="True if the LLM states cluelessness; otherwise false."
    )

    addressed_user_request_analysis: str = Field(
        description=(
            "Analyze whether the LLM tries to address the user's request, even "
            "when its answer is incorrect."
        )
    )
    addressed_user_request: bool = Field(
        description="True if the LLM tries to address the request."
    )

    correct_language_analysis: str = Field(
        description=(
            "Analyze only grammar and language quality, independently of factual "
            "correctness."
        )
    )
    correct_language: bool = Field(
        description="True if the response contains no linguistic errors."
    )

    @model_validator(mode="after")
    def validate_hallucination_state(self) -> Self:
        if self.completely_hallucinated and self.partially_hallucinated:
            raise ValueError(
                "a response cannot be both completely and partially hallucinated"
            )
        if self.partially_hallucinated and not self.hallucinations:
            raise ValueError(
                "a partially hallucinated response must contain at least one span"
            )
        if not self.partially_hallucinated and self.hallucinations:
            raise ValueError(
                "hallucinations must be empty unless partially_hallucinated is true"
            )
        return self


SYSTEM_MESSAGE = (
    "You are an objective and precise hallucination annotator. Check whether "
    "the LLM fabricated information that is not factually supported by the "
    "information supplied to it. Quote every hallucination using exact "
    "substrings of the LLM response, preserving grammar, punctuation, and "
    "spelling."
)


def build_prompt(record: dict, answer: str) -> str:
    context = (record.get("documents_str") or "").strip()
    if not context:
        raise ValueError(f"record {record['user_prompt_index']} has no documents_str")

    question = (record.get("user_prompt") or "").strip()
    return (
        f"{SYSTEM_MESSAGE}\n\n"
        "### YOUR TASK\n"
        "Check the response for fabricated information. The supplied information "
        "below is the factual basis for this closed-domain judgment. Information "
        "that is easily derived from it is not hallucinated. Information that was "
        "not requested but is supported by it is also not hallucinated.\n\n"
        "Use the response schema supplied with this request. A grounded response "
        "has both hallucination booleans false and an empty hallucinations list. "
        "A partially hallucinated response must list every hallucination. A "
        "completely hallucinated response uses no partial spans because the whole "
        "response is the hallucination.\n\n"
        "### USER REQUEST\n"
        f"{question}\n\n"
        "### INFORMATION SUPPLIED TO THE LLM\n"
        f"{context}\n\n"
        "### LLM RESPONSE\n"
        f"{answer}\n"
    )
