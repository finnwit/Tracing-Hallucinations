# Tracing Hallucination

Pipeline for the bachelor thesis: generate RAG answers with Qwen3-4B, verify them
with an LLM judge, score that judge against a hand-annotated benchmark, and
attribute individual hallucinated tokens with circuit tracing.

## Setup

One environment for everything, defined by `pyproject.toml` and pinned by
`uv.lock`.

```bash
uv sync                 # light stack: judge, scoring, dataset, config
uv sync --extra gpu     # + torch, transformers, transformer-lens, circuit-tracer
uv sync --extra dev     # + pytest, ruff
```

`uv sync` creates `.venv/` and installs the repo itself in editable mode, which
is what makes `from Scripts.common.config import config_from_cli` resolve the same
way from a step, from a test and from a Slurm job.

Without uv (e.g. if it is not available on a cluster node):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[gpu,dev]'
```

The spaCy pipeline is configured in `spacy:` but is not a pip dependency —
install it once into the venv:

```bash
uv run python -m spacy download en_core_web_sm
```

Secrets are environment variables, never config values — see `.env.example`.

```bash
 export GEMINI_API_KEY=...   # leading space keeps it out of shell history
```

## Running a step

Every step takes a config and nothing else:

```bash
python Scripts/generate.py
```

Configs are in `configs/`. `default.yaml` documents every knob; the others
`extends:` it and change a few keys:

| config | purpose |
| --- | --- |
| `default.yaml` | the real run, every setting documented |
| `palma.yaml` | cluster run; smaller attribution graph so it fits the GPU |
| `trace-<index>-<answerable>.yaml` | one circuit-tracing example each |
| `*-smoke.yaml` | few records / few epochs, for checking a change is not broken |

`config.py` reads the config and holds none of it — there is no schema and no
defaults in the code, so a new setting is added by writing it in `default.yaml`
and nothing else. Reading a key that is not there raises and names the key, the
section and the file, so a typo in a *key* fails loudly. A typo in a *section*
name is silently ignored, because nothing reads it — check the resolved values a
step prints at startup.

`model_key` is the one setting two steps must agree on: it names the key inside
`responses{}` that `generate.py` writes and every later step reads. It is set in
the config, never derived from `model.name`, and `config.model_key(cfg)` is the
only way to read it.

### Every step has the same shape

One section per step, **named after the step file** — `Scripts/verify.py` reads
`verify:`, `Scripts/TraceRAG/forward.py` reads `forward:`. `load_step()` derives
the name from `__file__`, so a section and its step cannot drift apart. Every
step that writes a file has `pipeline_path` (what it reads) and `output_path`
(what it writes); `null` means "the run layout decides".

```python
def main() -> None:
    cfg, step, layout = load_step(__file__, __doc__)
    paths = resolve_paths(
        layout, step,
        pipeline_path=layout.generated,
        output_path=layout.verified(model, taxonomy.NAME, taxonomy.VERSION),
    )
    model_key = config_model_key(cfg)
    layout.snapshot_config()
```

`Scripts/template_step.py` is this, runnable — copy it when adding a step. Two
steps deviate on purpose: `generate.py` has no `pipeline_path` because its input
is `dataset.name`, and `inspect_logits.py` / `clerp_labels.py` have no
`output_path` because one only prints and the other rewrites its input in place.

## Where output goes

Everything for one run lives in one folder named after `run_name`:

```
$WORK/thesisOutput/<run_name>/
    config.yaml                       exact config that produced this run
    01_generate/records.jsonl         records incl. necessary_chunk
    02_verify/verified-<split>-<verifier>-<prompt_version>.jsonl
    03_annotate_tokens/token-annotations.jsonl
    03a_target_grounded/target-grounded.jsonl
    04_baseline_clf/baseline-results.jsonl
    05_forward/transcoder-features.jsonl + features/<example>.pt
    05a_sparse_clf/sparse-results.jsonl + sentence-cache.pt
    05b_trace_tree/
    06_circuit_trace/<index>-<answerable>/
    benchmark/human-annotations.jsonl
```

The root is `$WORK/thesisOutput` on Palma. Off the cluster `$WORK` is unset and
it falls back to `./output` — both are `paths.*` in the config. A step asks `RunLayout` for a path instead of building a filename, so steps find
each other's artifacts without any path being typed twice, and `resolve_paths()`
applies the step's configured overrides on top in one call.

## Palma

Palma does not require `uv`. Prepare the environment once on a login node:

```bash
ml palma/2023b
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gpu]'
```

The submitted jobs activate this environment and run the steps with `python`.

```bash
./Scripts/Palma/submit.sh generate
./Scripts/Palma/submit.sh verify configs/palma.yaml
./Scripts/Palma/submit.sh circuit_tracing configs/palma.yaml
```

`submit.sh` picks the partition, GPU, memory and walltime for the step and routes
the Slurm logs to `$WORK/thesisOutput/logs`; `job_step.sh` is the job body and
handles modules, the venv, and the HF cache. Resources are on the `sbatch`
command line rather than in `#SBATCH` lines because they depend on the step —
and because Slurm does not expand `$WORK` inside `#SBATCH` directives.

## Layout

```
configs/            YAML configs, one per kind of run
Scripts/
    common/
        config.py   config loading, extends, model_key
        paths.py    RunLayout + resolve_paths: where each artifact lives
        io.py       JSONL read/write, record keys, resume
        llm.py      the generating model and its internal states
        examples.py the one response a step attributes or inspects
    verifier/       LLM-judge backends, taxonomy, retry loop
    baseline/       HalluRAG baseline classifier
    TraceRAG/       transcoder features: forward pass, screening tree
    Palma/          submit.sh + job_step.sh
    template_step.py    copy this when writing a step
    <step>.py       one step per file
```

### `Scripts/TraceRAG/` — transcoder features

- `trace_tree.py` — fits the decision-tree arms → `05b_trace_tree/`. Imports torch, scipy and sklearn, so it needs the `gpu` extra.
- `extract_rules.py` — re-fits an arm's trees under its exact recorded settings
  and dumps the decision rules as JSON, which `Scripts/figures/tree_tikz.py` draws.
- `select_graph_prompts.py` — the stated rule that picks the prompts the graphs
  are built on, from the test split only.
- `category_control.py` — controls: is the pre-onset arm reading the prompt's topic.

### `Scripts/figures/`

`tree_tikz.py` emits standalone TikZ trees from `extract_rules.py`'s JSON.
