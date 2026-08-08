"""The one response a step attributes or inspects."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from Scripts.common.io import iter_jsonl, read_index


@dataclass
class Example:
    example_id: str
    user_prompt_index: int
    answerable: bool
    model_key: str
    prompt: str
    context: str
    generated_text: str
    golden_answer: str | None
    target_token_index: int
    target_token_id: int
    target_token_start: int
    hallucinated: bool

    @property
    def trace_prompt(self) -> str:
        return self.prompt + self.generated_text[: self.target_token_start]


def target_token_index(annotation: dict, offset: int = 0) -> int:
    """Index of the first hallucinated token, or the last token when the
    response has none (grounded/clueless verdicts have no flagged span).

    offset shifts the result forward. The judge tends to open a span earlier
    than the token that actually diverges - on a shared prefix ("15" vs "1")
    the first flagged token is still the grounded one, and attributing it
    explains the wrong decision. Out of range is an error rather than a clamp:
    a silently moved target is a result about a slot nobody chose.
    """
    token_labels = annotation["token_labels"]
    if not token_labels:
        raise ValueError("no token labels for this req")
    for index, label in enumerate(token_labels):
        if label:
            break
    else:
        index = len(token_labels) - 1

    shifted = index + offset
    if not 0 <= shifted < len(token_labels):
        raise ValueError(
            f"target_token_offset {offset} moves the target from token {index} "
            f"to {shifted}, outside the {len(token_labels)} tokens of this response"
        )
    return shifted


def _annotated_model_key(record: dict, model_key: str | None) -> str:
    # which response in the record to read.
    responses = record["responses"]
    if model_key:
        return model_key
    for key, response in responses.items():
        if "annotate_tokens" in response:
            return key
    raise ValueError(
        f"no response with annotate_tokens in record {record.get('user_prompt_index')}; "
        "run Scripts/annotate_tokens.py first"
    )


def example_from_record(
    record: dict, model_key: str | None = None, offset: int = 0
) -> Example:
    model_key = _annotated_model_key(record, model_key)
    response = record["responses"][model_key]
    annotation = response["annotate_tokens"]
    target_index = target_token_index(annotation, offset)
    answerable = bool(record["answerable"])
    suffix = "answerable" if answerable else "unanswerable"

    return Example(
        example_id=f"{record['user_prompt_index']}-{suffix}",
        user_prompt_index=record["user_prompt_index"],
        answerable=answerable,
        model_key=model_key,
        prompt=response["prompt"],
        context=record["documents_str"],
        generated_text=annotation["generated_text"],
        golden_answer=record["reference_answer"],
        target_token_index=target_index,
        target_token_id=annotation["token_ids"][target_index],
        target_token_start=annotation["token_offsets"][target_index][0],
        hallucinated=bool(response["hallucinated"]),
    )


def build_example(
    path: Path,
    user_prompt_index: int,
    answerable: bool,
    model_key: str | None = None,
    offset: int = 0,
) -> Example:
    """The single example named by (user_prompt_index, answerable)."""
    record = read_index(path, user_prompt_index, answerable)
    return example_from_record(record, model_key, offset)


def iter_examples(
    path: Path, model_key: str | None = None, offset: int = 0
) -> Iterator[Example]:
    """Every annotated response in the file, streamed."""
    for record in iter_jsonl(path):
        yield example_from_record(record, model_key, offset)
