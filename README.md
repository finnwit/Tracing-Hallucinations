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
is what makes `from Scripts.common.config import load_config` resolve the same
way from a step, from a test and from a Slurm job.

Without uv (e.g. if it is not available on a cluster node):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[gpu,dev]'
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
| `smoke.yaml` | 20 records into a throwaway run folder, for checking a change is not broken |
| `benchmark.yaml` | re-score a changed verifier prompt on the human benchmark only |
| `palma.yaml` | cluster run; smaller attribution graph for 24 GB GPUs |

`config.py` reads the config and holds none of it — there is no schema and no
defaults in the code, so a new setting is added by writing it in
`default.yaml` and nothing else. Reading a key that is not there raises and
names the key, the section and the file, so a typo fails loudly rather than
silently taking some other value.

## Where output goes

Everything for one run lives in one folder named after `run_name`:

```
$WORK/thesisOutput/<run_name>/
    config.yaml                       exact config that produced this run
    01_generate/records.jsonl         records incl. necessary_chunk
    02_verify/verified-<verifier>-<prompt_version>.jsonl
    03_annotate_tokens/token-annotations.jsonl
    04_circuit_trace/<index>-<answerable>/
    benchmark/human-annotations.jsonl
    benchmark/score-judge.json
    analysis/inspect-logits.json
    logs/
```

The root is `$WORK/thesisOutput` on Palma. Off the cluster `$WORK` is unset and
it falls back to `./output` — both are `paths.*` in the config. A step asks
`RunLayout` for a path instead of building a filename, so steps find each
other's artifacts without any path being typed twice.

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
./Scripts/Palma/submit.sh circuit_trace configs/palma.yaml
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
        config.py   typed config: sections, loading, extends
        paths.py    RunLayout: where each artifact of a run lives
        io.py       JSONL read/write, record keys, resume
    _template_step.py   copy this when writing a step
    <step>.py       one step per file
    Palma/          submit.sh + job_step.sh
tests/              pytest
```

```bash
uv run pytest
```

## Migration state

The config, environment and run layout are in place. The step scripts have not
been ported yet — they still parse their own flags and are still named
`01_generate.py` etc.

Porting one script means: rename it to a valid module name, replace `parse_args`
with `load_config()`, and take paths from `RunLayout` instead of building
defaults from `REPO_ROOT / "output"`.

| now | becomes | notes |
| --- | --- | --- |
| `00_backfill_chunks.py` | dropped | folded into `generate.py`, which already writes `necessary_chunk` |
| `01_generate.py` | `generate.py` | `already_generated` → `io.existing_keys` |
| `02_verify.py` | `verify.py` | keep `PROMPT_VERSION` and the per-backend model/key-env fallbacks in the source; pass the resolved model and version to `layout.verified(model, prompt_version)` |
| `03_annotate_tokens.py` | `annotate_tokens.py` | |
| `04_circuit_trace.py` | `circuit_trace.py` | per-example folder from `layout.attribution_example_dir()` |
| `05_annotate_neuronpedia.py` | being replaced | no config section yet — add one when the new form is settled |
| `annotate_human.py` | unchanged | imports `split_sections` from `verify` directly |
| `inspect_logits.py` | unchanged | `importlib.import_module("04_...")` becomes a plain import |
| `score_judge.py` | unchanged | |

The `importlib.util.spec_from_file_location` blocks (in `annotate_human.py` and
both test files) disappear with the renames.
