#!/bin/bash
# Convert a HuggingFace checkpoint to the Megatron torch_dist format that slime
# trains from (needed as --ref-load / REF_LOAD for cold start, teacher RL, and
# distillation).
#
# Usage (dense, e.g. Qwen3-4B-Instruct-2507 — the defaults):
#   HF_CHECKPOINT=/path/to/Qwen3-4B-Instruct-2507 \
#   SAVE=/path/to/Qwen3-4B-Instruct-2507/torch_dist \
#       bash scripts/train/convert_hf_to_torch_dist.sh
#
# MoE (e.g. Qwen3-30B-A3B-Instruct-2507):
#   MODEL_CONFIG=scripts/models/qwen3-30B-A3B-Instruct-2507.sh \
#   HF_CHECKPOINT=/path/to/Qwen3-30B-A3B-Instruct-2507 \
#   SAVE=/path/to/Qwen3-30B-A3B-Instruct-2507/torch_dist \
#       bash scripts/train/convert_hf_to_torch_dist.sh

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
SLIME_DIR="${REPO_DIR}/third_party/slime"

# ===========================================================================
# KEY SETTINGS — every variable is env-overridable.
# ===========================================================================
# slime model-args file matching the base model (see scripts/models/).
# The rotary base is baked into the *-Instruct-2507 configs; for other configs
# export MODEL_ARGS_ROTARY_BASE before running if the default is wrong.
MODEL_CONFIG=${MODEL_CONFIG:-"${REPO_DIR}/scripts/models/qwen3-4B-Instruct-2507.sh"}
HF_CHECKPOINT=${HF_CHECKPOINT:?"set HF_CHECKPOINT to the HF checkpoint dir to convert"}
SAVE=${SAVE:?"set SAVE to the output torch_dist dir"}

# ---------------------------------------------------------------------------
MEGATRON_ROOT=${MEGATRON_ROOT:-/root/Megatron-LM}
export PYTHONPATH="${MEGATRON_ROOT}:${SLIME_DIR}:${PYTHONPATH:-}"

source "${MODEL_CONFIG}"
mkdir -p "${SAVE}"

python "${REPO_DIR}/tools/convert_hf_to_torch_dist.py" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "${HF_CHECKPOINT}" \
    --save "${SAVE}"
