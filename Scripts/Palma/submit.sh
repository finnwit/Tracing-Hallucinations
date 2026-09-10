#!/bin/bash
# Submit one pipeline step to Slurm with resources that suit it.
#
#   ./Scripts/Palma/submit.sh <step> [config]
#
#   ./Scripts/Palma/submit.sh generate
#   ./Scripts/Palma/submit.sh verify configs/palma.yaml
#   ./Scripts/Palma/submit.sh baseline/hallurag_clf_train configs/palma.yaml
#   ./Scripts/Palma/submit.sh circuit_tracing configs/trace-example.yaml
#
# Resources live here rather than in #SBATCH lines because they depend on the
# step, and because Slurm does not expand $WORK inside #SBATCH directives - the
# log path has to be built here to land under $WORK/thesisOutput.
# This script was written by Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
# Additional review and maintenance by OpenAI Codex on 2026-08-15.
# OpenAI. (2026). Codex [AI coding agent]. https://developers.openai.com/codex
set -euo pipefail

STEP="${1:?usage: submit.sh <step> [config] [step args...]}"
shift
CONFIG="${1:-configs/palma.yaml}"
if [ $# -gt 0 ]; then shift; fi
JOB_NAME="${STEP//\//-}"

LOG_DIR="${WORK:?WORK is not set - are you on Palma?}/thesisOutput/logs"
mkdir -p "$LOG_DIR"

# partition, gres, mem, time. Verification is API calls, so it wants no GPU;
# attribution is the memory-hungry one.
case "$STEP" in
  generate|baseline/hallurag_clf_train) RES=(--partition=gpu4090 --gres=gpu:1 --mem=32G --time=08:00:00 --cpus-per-task=4) ;;
  circuit_tracing|TraceRAG/forward) RES=(--partition=gpuh200 --gres=gpu:1 --mem=144G --time=10:00:00 --cpus-per-task=4) ;;
  TraceRAG/stage2_recurrence) RES=(--partition=gpuh200 --gres=gpu:1 --mem=144G --time=16:00:00 --cpus-per-task=4) ;;
  TraceRAG/hallucination_features) RES=(--partition=normal --mem=48G --time=12:00:00 --cpus-per-task=4) ;;
  TraceRAG/sparse_clf) RES=(--partition=normal --mem=48G --time=08:00:00 --cpus-per-task=4) ;;
  TraceRAG/sparse_clf_train) RES=(--partition=gpu4090 --gres=gpu:1 --mem=32G --time=24:00:00 --cpus-per-task=4) ;;
  inspect_logits)  RES=(--partition=gpu3090 --gres=gpu:1 --mem=32G --time=00:30:00 --cpus-per-task=4) ;;
  # Both load a spaCy transformer model over every record; the default
  # 16G/1h case is not enough for either.
  annotate_tokens) RES=(--partition=normal --mem=32G --time=04:00:00 --cpus-per-task=4) ;;
  target_grounded) RES=(--partition=normal --mem=32G --time=08:00:00 --cpus-per-task=4) ;;
  target_grounded) RES=(--partition=normal --mem=16G --time=02:00:00 --cpus-per-task=2) ;;
  prepare_verifier_benchmark) RES=(--partition=normal --mem=16G --time=02:00:00 --cpus-per-task=2) ;;
  verify|clerp_labels) RES=(--partition=normal --mem=16G --time=08:00:00 --cpus-per-task=4) ;;
  TraceRAG/trace_tree) RES=(--partition=zen4 --mem=48G --time=24:00:00 --cpus-per-task=4) ;;
  TraceRAG/graph_metrics) RES=(--partition=zen4 --mem=128G --time=08:00:00 --cpus-per-task=8) ;;
  # Reads the 27 GB tree cache, so it needs zen4's memory.
  TraceRAG/select_graph_prompts) RES=(--partition=zen4 --mem=256G --time=08:00:00 --cpus-per-task=4) ;;
  *)               RES=(--partition=normal --mem=16G --time=01:00:00 --cpus-per-task=2) ;;
esac

# TIME overrides the step's wall clock; sbatch lets the later option win.
#   TIME=2-00:00:00 ./Scripts/Palma/submit.sh TraceRAG/forward configs/foo.yaml
if [ -n "${TIME:-}" ]; then
  RES+=(--time="$TIME")
fi

# MEM likewise, e.g. MEM=256G for the decision trees over the full layer stack.
if [ -n "${MEM:-}" ]; then
  RES+=(--mem="$MEM")
fi

# PART likewise; a request larger than a normal node holds has to move partition.
if [ -n "${PART:-}" ]; then
  RES+=(--partition="$PART")
fi

set -x
sbatch \
  --job-name="$JOB_NAME" \
  --output="$LOG_DIR/%x-%j.out" \
  --error="$LOG_DIR/%x-%j.err" \
  --export=ALL,STEP="$STEP" \
  "${RES[@]}" \
  "$(dirname "$0")/job_step.sh" "$CONFIG" "$@"
