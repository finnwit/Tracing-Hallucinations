"""Candidate pool for the attribution graphs: test-split responses with a target slot.

    python Scripts/TraceRAG/select_graph_prompts.py --config configs/palma.yaml

Every test-split response that reached the tree cache, is at most `max_prompt_tokens` long
and has an attributable target token becomes one candidate row, filed under its cell
(hallucinated or grounded, answerable or unanswerable). Hallucinated responses are attributed
at their first flagged token, grounded ones at the token 03a_target_grounded matched.
"""

from __future__ import annotations

import __main__
from pathlib import Path

from Scripts.common.config import Config
from Scripts.common.config import model_key as config_model_key
from Scripts.common.examples import target_token_index as examples_target_token_index
from Scripts.common.io import iter_jsonl, write_jsonl
from Scripts.common.paths import RunLayout, load_step, resolve_paths
from Scripts.common.utils import anchor_index, sentence_bounds
from Scripts.TraceRAG import trace_tree as tt

# The cache was pickled by trace_tree running as __main__, so its dataclasses
# were recorded with module "__main__". Re-export them there before unpickling.
for _n in dir(tt):
    _o = getattr(tt, _n)
    if isinstance(_o, type):
        setattr(__main__, _n, _o)

CELLS = (
    ("hallucinated", "answerable"),
    ("hallucinated", "unanswerable"),
    ("grounded", "answerable"),
    ("grounded", "unanswerable"),
)


def first_flagged_sentence(bounds: list[tuple[int, int]],
                           token_offsets: list, token_labels: list[int]) -> int | None:
    """Index of the first sentence carrying a flagged token, or None if unflagged.

    A sentence covers (end of the previous sentence, its own end], so a flag in the
    whitespace between two sentences still lands in one.
    """
    flagged = [(start, end)
               for (start, end), label in zip(token_offsets, token_labels, strict=True)
               if label]
    if not flagged:
        return None
    previous_end = 0
    for index, (_, end) in enumerate(bounds):
        if any(stop > previous_end and start < end for start, stop in flagged):
            return index
        previous_end = end
    # A flag past the last sentence end sits in a trailing fragment the splitter dropped.
    return len(bounds) - 1 if bounds else None


def resolved_sentences(annotation: dict) -> list[tuple[tuple[int, int], int]]:
    """Each NLTK sentence as ((start_char, end_char), end_token_index).

    A sentence whose end character resolves to no token is dropped.
    """
    offsets = annotation["token_offsets"]
    resolved = []
    for bound in sentence_bounds(annotation["generated_text"]):
        token = anchor_index(offsets, bound[1])
        if token is not None:
            resolved.append((bound, int(token)))
    return resolved


def target_slots(path: Path, model_key: str) -> dict[tuple[int, bool], dict]:
    """Per response, the token the graph will attribute at.

    Hallucinated: the first flagged token. Grounded: the token `target_grounded` matched
    to a hallucinated example.
    """
    slots = {}
    for record in iter_jsonl(path):
        response = record["responses"][model_key]
        annotation = response["annotate_tokens"]
        labels = list(annotation["token_labels"])
        hallucinated = bool(response.get("hallucinated")) or any(labels)
        if hallucinated:
            if 1 not in labels:
                continue
            index = labels.index(1)
        else:
            if annotation.get("verdict") != "targeted":
                continue
            target = annotation.get("target_token")
            offsets = annotation.get("token_offsets") or []
            index = next(
                (i for i, (start, _) in enumerate(offsets) if start == target["start"]),
                None,
            )
            if index is None:
                continue
        # The token circuit_tracing lands on with target_token_offset 0: `index` again for a
        # hallucinated response, the last token for a grounded one.
        default_index = examples_target_token_index(annotation, 0)

        sentences: list[tuple[tuple[int, int], int]] = []
        flagged_sentence = None
        if annotation.get("generated_text") is not None:
            sentences = resolved_sentences(annotation)
            flagged_sentence = first_flagged_sentence(
                [bound for bound, _ in sentences], annotation["token_offsets"], labels,
            )

        slots[(int(record["user_prompt_index"]), bool(record["answerable"]))] = {
            "hallucinated": hallucinated,
            "token_index": int(index),
            "offset_zero_token_index": int(default_index),
            "target_token_offset": int(index) - int(default_index),
            "response_tokens": len(labels),
            "first_flagged_sentence": flagged_sentence,
        }
    return slots


def run(cfg: Config, step: Config, layout: RunLayout) -> None:
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.target_grounded,
        output_path=layout.graph_candidates,
        transcoder_path=layout.transcoder_features_dir,
        cache_path=layout.tree_cache,
    )
    max_prompt_tokens = int(step.max_prompt_tokens)
    model_key = config_model_key(cfg)

    print(f"run:    {cfg.run_name}")
    print(f"root:   {layout.root}")
    print(f"config: {cfg.source_config}")
    print(f"in:     {paths.pipeline_path}")
    print(f"cache:  {paths.cache_path}")
    print(f"out:    {paths.output_path}")

    slots = target_slots(paths.pipeline_path, model_key)
    print(f"slots: {len(slots)} responses carry an attributable target token")

    cache = tt.check_cache(
        cfg=step,
        model_key=model_key,
        in_path=layout.transcoder_features,
        transcoder_path=paths.transcoder_path,
        out_path_cache=paths.cache_path,
    )

    candidates = {cell: [] for cell in CELLS}
    for prompt in cache:
        if prompt.split != step.split:
            continue
        key = (int(prompt.user_prompt_index), bool(prompt.answerable))
        slot = slots.get(key)
        if slot is None:
            continue
        prompt_tokens = int(prompt.response_start)
        if prompt_tokens > max_prompt_tokens:
            continue
        cell = ("hallucinated" if slot["hallucinated"] else "grounded",
                "answerable" if prompt.answerable else "unanswerable")
        candidates[cell].append({
            "user_prompt_index": key[0],
            "answerable": key[1],
            "label": cell[0],
            "stratum": cell[1],
            "target_token_index": slot["token_index"],
            "offset_zero_token_index": slot["offset_zero_token_index"],
            "target_token_offset": slot["target_token_offset"],
            "prompt_tokens": prompt_tokens,
            "response_tokens": slot["response_tokens"],
            "first_flagged_sentence": slot["first_flagged_sentence"],
        })

    for cell in CELLS:
        pool = candidates[cell]
        print(f"cell {cell[0]:>13}/{cell[1]:<13} {len(pool)} candidates")
        if not pool:
            raise SystemExit(f"no candidates in cell {cell[0]}/{cell[1]} (pool size {len(pool)})")

    layout.snapshot_config()
    write_jsonl(paths.output_path, [c for cell in CELLS for c in candidates[cell]])


def main() -> None:
    run(*load_step(__file__, __doc__))


if __name__ == "__main__":
    main()
