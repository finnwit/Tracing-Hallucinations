"""Step 5: per-sentence internal states of the model under study.

    python Scripts/extract_internal_states.py
    python Scripts/extract_internal_states.py --config configs/palma.yaml

Replays every annotated response through the model in one forward pass and reads
two things at the last token of each sentence:

    cev  the residual stream leaving a block   (Qwen3-4B: 2560 dims)
    iav  that block's MLP hidden layer         (Qwen3-4B: 9728 dims)

HalluRAG calls these the contextualized embedding vector and the intermediate
activation vector. ``internal_states.layers`` names depths as fractions of the
network, so 0.5/1.0 mean the same relative place in a model of any size and
become the blocks cev_50, iav_50, cev_100, iav_100.

Writes ``05_internal_states/internal-states-<model>.npz`` - one array per block,
one row per sentence - beside a row-aligned ``-sentences.jsonl`` carrying the
label and the prompt each row came from. Row i of every array is line i of the
sidecar; step 6 has no other way to tie a vector to what it means.

Replaying is what makes this correct: a causal forward pass over
prompt + response puts, at each response token, exactly the state the model held
when it produced the next one. Nothing is regenerated, so the states describe
the text the judge actually labelled.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import iter_jsonl, read_jsonl, resolve_model_key
from Scripts.common.paths import RunLayout

# A sentence ends at .!? plus any closing quote or bracket, or at a newline run.
# Terminal punctuation belongs to the sentence it closes; a newline does not.
_BOUNDARY = re.compile(r"""[.!?]+["')\]]*(?=\s|$)|\n+""")
_WORD_BEFORE = re.compile(r"([A-Za-z][A-Za-z.]*)$")
# A period after one of these is not a sentence end. Kept short on purpose:
# every entry costs a real boundary somewhere, and the lowercase-successor rule
# below catches the long tail.
_ABBREVIATIONS = frozenset(
    "dr mr mrs ms prof st jr sr inc ltd co vs etc eg ie cf al fig no approx "
    "dept est ca ch pp vol".split()
)


def _is_boundary(text: str, match: re.Match[str]) -> bool:
    """Whether this match really ends a sentence.

    A period is the ambiguous one: it also ends abbreviations, initials and
    acronyms. '!' and '?' and newline runs are taken at face value.
    """
    if text[match.start()] != ".":
        return True
    word = _WORD_BEFORE.search(text[: match.start()])
    if word:
        raw = word.group(1)
        if "." in raw:                      # an acronym: U.S., e.g., i.e.
            return False
        if raw.lower() in _ABBREVIATIONS or len(raw) == 1:   # "Dr." / "J. Smith"
            return False
    rest = text[match.end():].lstrip()
    return not (rest and rest[0].islower())  # a sentence does not open lowercase


def split_sentences(text: str, min_chars: int) -> list[tuple[int, int]]:
    """Character spans of each sentence, covering all of `text`.

    Fragments below `min_chars` are merged into their neighbour rather than
    dropped: a hallucinated token that fell outside every sentence would be a
    positive label with no vector attached to it. Merging never crosses a line
    break, so a short list item stays its own row instead of being fused onto
    whatever preceded the newline.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        if not _is_boundary(text, match):
            continue
        end = match.end() if text[match.start()] in ".!?" else match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    if not spans:
        return []

    merged: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        crosses_newline = bool(merged) and "\n" in text[merged[-1][1]:span_start]
        if merged and not crosses_newline and (span_end - span_start) < min_chars:
            merged[-1] = (merged[-1][0], span_end)
        else:
            merged.append((span_start, span_end))
    # A short opening fragment has no predecessor, so it merges forward instead.
    while (len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_chars
           and "\n" not in text[merged[0][1]:merged[1][0]]):
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)

    # Tighten each span onto non-whitespace so offsets line up with tokens.
    tightened = []
    for span_start, span_end in merged:
        while span_start < span_end and text[span_start].isspace():
            span_start += 1
        while span_end > span_start and text[span_end - 1].isspace():
            span_end -= 1
        if span_end > span_start:
            tightened.append((span_start, span_end))
    return tightened


def layer_indices(fractions: list[float], n_layers: int) -> dict[str, int]:
    """Block index per depth fraction, keyed by the percentage used in names."""
    indices = {}
    for fraction in fractions:
        index = min(max(int(round(fraction * n_layers)) - 1, 0), n_layers - 1)
        indices[str(int(round(fraction * 100)))] = index
    return indices


def load_model(cfg: Config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    print(f"Loading {cfg.model.name}...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=getattr(torch, cfg.model.dtype),
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return tokenizer, model


class StateReader:
    """Captures resid_post and the MLP hidden layer at chosen blocks.

    Both come from forward hooks on the decoder layers rather than from
    ``output_hidden_states``: that tuple's last entry is the *normalised*
    residual, so cev_100 would be a differently scaled quantity from cev_50.
    Hooking every block reads the same thing at every depth.
    """

    def __init__(self, model: Any, indices: dict[str, int], kinds: list[str]) -> None:
        self.captured: dict[str, Any] = {}
        self.handles: list[Any] = []
        layers = model.model.layers

        for name, index in indices.items():
            if "cev" in kinds:
                self.handles.append(
                    layers[index].register_forward_hook(self._store(f"cev_{name}", 0))
                )
            if "iav" in kinds:
                # The MLP hidden layer is exactly what down_proj consumes:
                # act_fn(gate_proj(x)) * up_proj(x).
                self.handles.append(
                    layers[index].mlp.down_proj.register_forward_pre_hook(
                        self._store_input(f"iav_{name}")
                    )
                )

    def _store(self, key: str, position: int):
        def hook(_module, _args, output):
            tensor = output[position] if isinstance(output, tuple) else output
            self.captured[key] = tensor.detach()[0].float()
        return hook

    def _store_input(self, key: str):
        def hook(_module, args):
            self.captured[key] = args[0].detach()[0].float()
        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def sentence_rows(record: dict, annotation: dict, min_sentence_chars: int,
                  clueless: str) -> list[dict] | None:
    """One row per sentence of this response, or None if it is not usable."""
    verdict = annotation["verdict"]
    if verdict == "clueless" and clueless == "exclude":
        return None

    text = annotation["generated_text"]
    offsets = annotation["token_offsets"]
    token_labels = annotation["token_labels"]
    rows = []
    for order, (start, end) in enumerate(split_sentences(text, min_sentence_chars)):
        covered = [i for i, (s, e) in enumerate(offsets) if e > start and s < end]
        if not covered:
            continue
        # A clueless response counts as grounded only when the config says so;
        # a refusal is not a groundedness decision.
        label = 0 if verdict != "hallucinated" else int(
            any(token_labels[i] for i in covered)
        )
        rows.append({
            "user_prompt_index": record["user_prompt_index"],
            "answerable": bool(record["answerable"]),
            "sentence_index": order,
            "verdict": verdict,
            "label": label,
            "token_index": covered[-1],       # last token of the sentence
            "n_tokens": len(covered),
            "char_start": start,
            "char_end": end,
            "sentence": text[start:end],
        })
    return rows


def iter_annotated(path: Path, model_key: str) -> Iterator[tuple[dict, dict, dict]]:
    for record in iter_jsonl(path):
        response = record["responses"].get(model_key)
        if response is None or "annotate_tokens" not in response:
            continue
        yield record, response, response["annotate_tokens"]


def run(cfg: Config) -> None:
    import torch

    layout = RunLayout(cfg)
    states = cfg.internal_states
    in_path = layout.pick(states.pipeline_path, layout.token_annotations)
    out_path = layout.pick(states.output_path, layout.internal_states)
    sidecar = RunLayout.sentence_index(out_path)

    if not in_path.exists():
        raise SystemExit(f"No token annotations at {in_path} - run step 3 first.")

    records = read_jsonl(in_path)
    if not records:
        raise SystemExit(f"No records in {in_path}")
    model_key = resolve_model_key(records, cfg.get("model_key"))

    print(f"run:    {cfg.run_name}")
    print(f"in:     {in_path} ({len(records)} responses, model_key={model_key})")
    print(f"out:    {out_path}")

    tokenizer, model = load_model(cfg)
    n_layers = model.config.num_hidden_layers
    indices = layer_indices(list(states.layers), n_layers)
    kinds = list(states.kinds)
    print(f"model:  {n_layers} layers, hidden {model.config.hidden_size}, "
          f"mlp {model.config.intermediate_size}")
    print(f"blocks: {', '.join(f'{k}_{n} (layer {i})' for n, i in indices.items() for k in kinds)}")

    reader = StateReader(model, indices, kinds)
    device = next(model.parameters()).device
    collected: dict[str, list[np.ndarray]] = {}
    meta: list[dict] = []
    skipped = 0
    limit = states.limit

    try:
        for seen, (record, response, annotation) in enumerate(
            iter_annotated(in_path, model_key)
        ):
            if limit is not None and len(meta) >= limit:
                break
            rows = sentence_rows(record, annotation, states.min_sentence_chars,
                                 states.clueless)
            if not rows:
                skipped += 1
                continue

            prompt_ids = tokenizer(response["prompt"], add_special_tokens=False)["input_ids"]
            # Step 3's token_ids are reused rather than re-tokenised: they are
            # what its char offsets and labels index into.
            input_ids = torch.tensor([prompt_ids + annotation["token_ids"]], device=device)
            with torch.no_grad():
                model(input_ids)

            offset = len(prompt_ids)
            for row in rows:
                position = offset + row["token_index"]
                for key, tensor in reader.captured.items():
                    collected.setdefault(key, []).append(
                        tensor[position].cpu().numpy().astype(np.float32)
                    )
                meta.append(row)

            if seen % 50 == 0:
                print(f"  {seen} responses -> {len(meta)} sentences")
    finally:
        reader.close()

    if not meta:
        raise SystemExit("No usable sentences; nothing written.")

    arrays = {key: np.stack(values) for key, values in collected.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    with sidecar.open("w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    layout.snapshot_config()

    total_mb = sum(a.nbytes for a in arrays.values()) / 1e6
    positives = sum(row["label"] for row in meta)
    print(f"\n{len(meta)} sentences from {len(meta) and len(set((m['user_prompt_index'], m['answerable']) for m in meta))} responses"
          f" ({skipped} responses skipped)")
    print(f"{positives} hallucinated ({positives / len(meta):.1%})")
    for key, array in arrays.items():
        print(f"  {key}: {array.shape}")
    print(f"wrote {out_path} ({total_mb:.0f} MB) and {sidecar.name}")


def main() -> None:
    run(config_from_cli(__doc__))


if __name__ == "__main__":
    main()
