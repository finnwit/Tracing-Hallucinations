#!/bin/bash
# Submit one pipeline step to Slurm with resources that suit it.
#
#   ./Scripts/Palma/submit.sh <step> [config] [step args...]
#
#   ./Scripts/Palma/submit.sh generate
#   ./Scripts/Palma/submit.sh verify configs/palma.yaml -o verify.limit=20
#   ./Scripts/Palma/submit.sh circuit_trace configs/palma.yaml \
#       -o circuit_trace.user_prompt_index=1237 -o circuit_trace.answerable=true
#
# Resources live here rather than in #SBATCH lines because they depend on the
# step, and because Slurm does not expand $WORK inside #SBATCH directives - the
# log path has to be built here to land under $WORK/thesisOutput.
# This script was written by Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai
set -euo pipefail

STEP="${1:?usage: submit.sh <step> [config] [step args...]}"
shift
CONFIG="${1:-configs/palma.yaml}"
if [ $# -gt 0 ]; then shift; fi

LOG_DIR="${WORK:?WORK is not set - are you on Palma?}/thesisOutput/logs"
mkdir -p "$LOG_DIR"

# partition, gres, mem, time. Verification is API calls, so it wants no GPU;
# attribution is the memory-hungry one.
case "$STEP" in
  generate)        RES=(--partition=gpu4090 --gres=gpu:1 --mem=32G --time=04:00:00 --cpus-per-task=4) ;;
  circuit_trace)   RES=(--partition=gpuh200 --gres=gpu:1 --mem=64G --time=04:00:00 --cpus-per-task=4) ;;
  inspect_logits)  RES=(--partition=gpu3090 --gres=gpu:1 --mem=32G --time=00:30:00 --cpus-per-task=4) ;;
  annotate_tokens) RES=(--partition=normal --mem=16G --time=01:00:00 --cpus-per-task=2) ;;
  verify|score_judge)
                   RES=(--partition=normal --mem=16G --time=08:00:00 --cpus-per-task=4) ;;
  *)               RES=(--partition=normal --mem=16G --time=01:00:00 --cpus-per-task=2) ;;
esac

set -x
sbatch \
  --job-name="$STEP" \
  --output="$LOG_DIR/%x-%j.out" \
  --error="$LOG_DIR/%x-%j.err" \
  --export=ALL,STEP="$STEP" \
  "${RES[@]}" \
  "$(dirname "$0")/job_step.sh" "$CONFIG" "$@"
