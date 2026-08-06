#!/bin/bash
# Generic job body: runs one pipeline step under one config.
#
# Submit it through submit.sh, which picks the resources for the step and routes
# the Slurm logs into $WORK/thesisOutput/logs:
#
#   ./Scripts/Palma/submit.sh verify configs/palma.yaml -o verify.limit=20
#
# Everything after the config is forwarded to the step, so config overrides work
# the same as they do locally. Direct sbatch also works if you name the
# resources yourself:
#
#   STEP=generate sbatch --partition=gpu4090 --gres=gpu:1 --time=04:00:00 \
#       Scripts/Palma/job_step.sh configs/palma.yaml
# This script was written by Claude Sonnet 4.6 (Large language model) Anthropic. (2026). https://claude.ai

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=fwitzenh@uni-muenster.de

set -euo pipefail

STEP="${STEP:?set STEP to a script in Scripts/, e.g. STEP=verify}"
CONFIG="${1:-configs/palma.yaml}"
shift || true

REPO_ROOT="${REPO_ROOT:-/home/f/fwitzenh/Bachelor}"
SCRIPT_PATH="$REPO_ROOT/Scripts/${STEP}.py"
if [ ! -f "$SCRIPT_PATH" ]; then
  echo "No such step: $SCRIPT_PATH" >&2
  exit 1
fi

# Slurm exports the submission shell's environment. Reload the toolchain from a
# clean state on the compute node so Python does not inherit incompatible
# login-node libraries (which otherwise surface as SIGILL/exit 132).
module purge
ml palma/2023b
ml GCCcore/13.2.0
ml Python/3.11.5
ml CUDA/12.4.0

# Use the environment prepared on the login node.
source "$REPO_ROOT/.venv/bin/activate"

# Caches and offline mode are environment, not configuration: the config only
# says what to compute, the job says where the machine keeps its files.
export HF_TOKEN="${HF_TOKEN:-}"
export HF_HOME="${HF_HOME:-$WORK/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$WORK/.cache/huggingface/hub}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Compute nodes have no network. Set HF_OFFLINE=0 when submitting a step that
# must stream the dataset from a node that does.
if [ "${HF_OFFLINE:-1}" = "1" ]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

cd "$REPO_ROOT"

CMD=(python -X faulthandler -u "$SCRIPT_PATH" --config "$CONFIG" "$@")
printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
