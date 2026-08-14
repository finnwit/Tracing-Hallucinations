"""Shared utils"""
import os
import re


# Function taken from https://github.com/F4biian/HalluRAG/blob/main/models/utils.py
# Original author: Ridder & Schilling (2024)
def sentence_split(text: str, line_split=True) -> list[str]:
    from nltk import tokenize

    enumeration_pattern = r'([^\S\n]*)(\d+\.)'
    placeholder_pattern = lambda match: f"NUMBERENUMPLACEHOLDER{match.group(1)}{match.group(2)[:-1]}#NUMBERENUMPLACEHOLDER"
    text_with_placeholders = re.sub(enumeration_pattern, placeholder_pattern, text)

    sentences = []
    if line_split:
        for section in text_with_placeholders.split("\n"):
            for sent in tokenize.sent_tokenize(section):
                s = re.sub(r'NUMBERENUMPLACEHOLDER([^\S\n]*)(\d+)#NUMBERENUMPLACEHOLDER', r'\1\2.', sent).strip()
                if len(s) <= 0:
                    continue
                sentences.append(s)
    else:
        for sent in tokenize.sent_tokenize(text_with_placeholders):
            s = re.sub(r'NUMBERENUMPLACEHOLDER([^\S\n]*)(\d+)#NUMBERENUMPLACEHOLDER', r'\1\2.', sent).strip()
            if len(s) <= 0:
                continue
            sentences.append(s)

    return sentences


# Function taken from https://github.com/F4biian/HalluRAG/blob/main/models/utils.py
# Original author: Ridder & Schilling (2024)

def cum_concat(response, sentences, sentence_start_indices) -> list[str]:
    cum_sentences = []

    # Calculate the end index of each sentence
    sentence_end_indices = [sentence_start_indices[i] + len(sentences[i]) for i in range(len(sentence_start_indices))]

    for end_index in sentence_end_indices:
        cum_sentences.append(response[:end_index])

    return cum_sentences



# Function taken from https://github.com/F4biian/HalluRAG/blob/main/models/utils.py
# Original author: Ridder & Schilling (2024)
# Cite from Ridder & Schilling (2024)
# Function taken from https://github.com/oneal2000/MIND/blob/main/utils/gen.py#L93
# Original authors: Weihang Su et al. (2024)
def get_pe(logit, id_, start_at):
    import torch
    import torch.nn.functional as F

    probabilities = F.softmax(logit, dim=2)
    log_probabilities = torch.log(probabilities)
    entropy = -probabilities * log_probabilities
    entropy_sum = torch.sum(entropy, dim=-1)

    pl = []
    el = []
    for i, idx in enumerate(id_[1:]):
        if i < start_at - 1:
            continue
        pl.append(probabilities[0][i][idx].item())
        el.append(entropy_sum[0][i].item())
    return pl, el


def resolve_model_key(records: list[dict], configured: str | None) -> str:
    """The key inside responses{} to work on.

    None means "the only model in this file", which is the normal case; it is
    read from the first record that has one rather than assumed.
    """
    if configured:
        return configured
    for record in records:
        responses = record.get("responses") or {}
        if responses:
            return next(iter(responses))
    raise SystemExit("No responses{} found in any record; set model_key in the config.")


_TRAILING_SPECIAL = re.compile(r"(?:\s*<\|[^|>]*\|>)+\s*$")


def clean_generated_text(text: str) -> str:
    """Remove trailing model-control tokens from generated text."""
    return _TRAILING_SPECIAL.sub("", text)


def _occurrences(text: str, substring: str) -> list[int]:
    positions = []
    start = 0
    while True:
        position = text.find(substring, start)
        if position < 0:
            return positions
        positions.append(position)
        start = position + 1


def locate_substring(text: str, context: str, substring: str) -> int:
    """Locate an exact substring, using surrounding context if it is repeated."""
    relative = context.find(substring)
    if relative >= 0:
        candidates = [position + relative for position in _occurrences(text, context)]
        candidates = [
            position
            for position in candidates
            if text[position : position + len(substring)] == substring
        ]
        if len(candidates) == 1:
            return candidates[0]

    candidates = _occurrences(text, substring)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"substring is not in the source text: {substring!r}")
    raise ValueError(
        "substring occurs more than once and its context does not disambiguate "
        f"it: {substring!r}"
    )


def annotate_cumulative_targets(
    answer: str,
    sentence_data: list[dict],
    spans: list[dict],
) -> list[dict]:
    # sets the target for sentence-level classification. If newly introduced sentence is part of hallucination, it will be flagged
    annotated = []
    previous_end = 0

    for item in sentence_data:
        cumulative = item.get("cum_sentence")
        if not isinstance(cumulative, str):
            raise ValueError("sentence_data entry has no string cum_sentence")
        if not answer.startswith(cumulative):
            raise ValueError("cum_sentence is not a prefix of generated_text")

        current_end = len(cumulative)
        if current_end < previous_end:
            raise ValueError("cum_sentence entries are not in cumulative order")

        labeled = dict(item)
        labeled["target"] = any(
            span["end"] > previous_end and span["start"] < current_end
            for span in spans
        )
        annotated.append(labeled)
        previous_end = current_end

    return annotated


def required_env(name: str) -> str:
    """Return a required environment variable or stop with a clear error."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"${name} is not set")
    return value
