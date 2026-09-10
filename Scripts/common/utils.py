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


def sentence_bounds(text: str, line_split=True) -> list[tuple[int, int]]:
    """(start, end) character offsets of every NLTK sentence in `text`.

    Each sentence is located from the end of the previous one, so a sentence repeated
    later in the text resolves to its own occurrence.
    """
    bounds = []
    cursor = 0
    for sentence in sentence_split(text, line_split=line_split):
        start = text.find(sentence, cursor)
        if start < 0:
            continue
        end = start + len(sentence)
        bounds.append((start, end))
        cursor = end
    return bounds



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


_TRAILING_SPECIAL = re.compile(r"(?:\s*<\|[^|>]*\|>)+\s*$")


def clean_generated_text(text: str) -> str:
    """Remove trailing model-control tokens from generated text."""
    return _TRAILING_SPECIAL.sub("", text)



def locate_substring(text: str, context: str, substring: str) -> int:
    """Locate an exact substring, using surrounding context if it is repeated."""

    # first try in the context bcs this can contain less multiple occurrences 
    relative = context.find(substring)
    if relative >= 0:
        start = text.find(context)
        if start >=0 and text.find(context, start + 1) < 0:
            return relative + start

    substring_index = text.find(substring)
    if substring_index < 0:
        raise ValueError("substring is not in source text")
    
    if text.find(substring, substring_index + 1) <0:
        return substring_index

    raise ValueError("substring occurs more than once and context does not help")


def anchor_index(offsets: list[list[int]], end: int) -> int | None:
    """The token holding the last character of a cumulative sentence.

    Almost every sentence end is a token boundary; the covering token is the fallback.
    """
    for index, (_, stop) in enumerate(offsets):
        if stop == end:
            return index
    for index, (start, stop) in enumerate(offsets):
        if start < end <= stop:
            return index
    return None


def annotate_cumulative_targets(answer: str,sentence_data: list[dict],spans: list[dict]) -> list[dict]:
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

# 8 MiB reads measured fastest on a 1 GB JSONL; 1 MiB is within 6%, mmap and a
# `wc -l` subprocess are both roughly twice as slow.
_COUNT_CHUNK = 8 * 1024 * 1024


def line_len(path) -> int:
    """Number of lines in a file, streamed in constant memory.

    Used only for progress-bar totals, so it counts lines rather than parsing
    records. Reading in chunks keeps this O(1) in memory, which is what makes it
    safe on the multi-gigabyte artifacts: a 2 GB file costs one 8 MiB buffer.

    Unlike `wc -l`, a final line with no trailing newline is counted, so the
    total matches what iter_jsonl() will actually yield.
    """
    count = 0
    last = b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(_COUNT_CHUNK):
            count += chunk.count(b"\n")
            last = chunk[-1:]
    return count + (last != b"\n")
