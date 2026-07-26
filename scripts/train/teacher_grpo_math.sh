#!/bin/bash
# Stage 2 (teacher GRPO), math (ReTool): RL-train the teacher, initialized from
# the stage-1 cold-start model. The on-policy rollouts saved here become the
# replayed-prefix pool for student distillation (stage 3).
#
# Before running, re-materialize the cold-start checkpoint into a clean
# HF + torch_dist pair (see README "Teacher GRPO"):
#   bash scripts/train/convert_torch_dist_to_hf.sh   # cold-start iter -> HF
#   bash scripts/train/convert_hf_to_torch_dist.sh   # HF -> torch_dist
# then point HF_CHECKPOINT / REF_LOAD at them.
#
# RL prompts:
#   hf download baohao/math-train --repo-type dataset --local-dir /path/to/rl_data
#
# Pick the base model with MODEL (default qwen3-4b), which sets the slime config
# and parallelism / optimizer offload automatically:
#   qwen3-4b   -> qwen3-4B-Instruct-2507.sh      TP2 EP1  2 GPUs/engine  mem 0.6
#   qwen3-8b   -> qwen3-8B.sh                     TP2 EP1  2 GPUs/engine  mem 0.5
#   qwen3-30b  -> qwen3-30B-A3B-Instruct-2507.sh  TP4 EP4  8 GPUs/engine  mem 0.3 + offload
#
# Usage:
#   MODEL=qwen3-4b \
#   HF_CHECKPOINT=/path/to/sft_hf \
#   REF_LOAD=/path/to/sft_torch_dist \
#   PROMPT_DATA=/path/to/rl_data/train.jsonl \
#   SAVE_DIR=/path/to/teacher_run \
#       bash scripts/train/teacher_grpo_math.sh
#
# No in-training eval; final accuracy is measured separately with
# scripts/eval/math.sh. Any preset value can be overridden explicitly, e.g. TP_SIZE=4.

set -ex

export PYTHONUNBUFFERED=1
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
# torch._inductor builds a cache path via getpass.getuser(); on container UIDs
# missing from /etc/passwd that crashes, so pin the cache dir.
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_cache}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
RELEASE_DIR="${REPO_DIR}/train"
SRC_DIR="${RELEASE_DIR}/src"
SLIME_DIR="${REPO_DIR}/third_party/slime"

# ===========================================================================
# KEY SETTINGS — what you most likely need to change.
# ===========================================================================

# --- Model preset (config + parallelism + rollout engine / memory) ----------
# Each preset also sets the per-model RL knobs (rollout GPUs/engine, SGLang mem
# fraction, max tokens/gpu, weights-backuper). Any can be overridden explicitly.
MODEL=${MODEL:-qwen3-4b}
case "${MODEL}" in
    qwen3-4b)
        _MODEL_CONFIG="qwen3-4B-Instruct-2507.sh"
        _TP=2; _EP=1; _OFFLOAD=0; _ENGINE=2; _MEM=0.6; _MAXTOK=9216;  _BACKUPER_OFF=0; _NROLLOUT=3000 ;;
    qwen3-8b)
        _MODEL_CONFIG="qwen3-8B.sh"
        _TP=2; _EP=1; _OFFLOAD=0; _ENGINE=2; _MEM=0.5; _MAXTOK=16400; _BACKUPER_OFF=0; _NROLLOUT=200 ;;
    qwen3-30b)
        _MODEL_CONFIG="qwen3-30B-A3B-Instruct-2507.sh"
        _TP=4; _EP=4; _OFFLOAD=1; _ENGINE=8; _MEM=0.3; _MAXTOK=16400; _BACKUPER_OFF=1; _NROLLOUT=200 ;;
    *)
        echo "Unknown MODEL='${MODEL}'. Use qwen3-4b, qwen3-8b, or qwen3-30b" >&2
        echo "(or set MODEL_CONFIG/TP_SIZE/EP_SIZE/OPTIMIZER_OFFLOAD explicitly)." >&2
        exit 1 ;;
esac
MODEL_CONFIG=${MODEL_CONFIG:-"${REPO_DIR}/scripts/models/${_MODEL_CONFIG}"}

# --- Checkpoints (the cold-start round-trip outputs) ------------------------
HF_CHECKPOINT=${HF_CHECKPOINT:?"set HF_CHECKPOINT to the cold-start HF checkpoint"}
REF_LOAD=${REF_LOAD:?"set REF_LOAD to the cold-start torch_dist checkpoint"}
SAVE_DIR=${SAVE_DIR:?"set SAVE_DIR to the teacher output dir"}

# --- Data -------------------------------------------------------------------
PROMPT_DATA=${PROMPT_DATA:?"set PROMPT_DATA to the RL prompt jsonl (baohao/math-train train.jsonl)"}

# --- GPUs / parallelism (defaults from the MODEL preset) --------------------
NUM_GPUS=${NUM_GPUS:-8}
TP_SIZE=${TP_SIZE:-${_TP}}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
EP_SIZE=${EP_SIZE:-${_EP}}
ETP_SIZE=${ETP_SIZE:-1}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-${_MAXTOK}}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-${_OFFLOAD}}
# GPUs per SGLang rollout engine (rollout and training colocate on NUM_GPUS).
ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-${_ENGINE}}
SGLANG_MEM_FRACTION_STATIC=${SGLANG_MEM_FRACTION_STATIC:-${_MEM}}
# Skip the rollout weights backuper (needed for the 30B MoE to save memory).
DISABLE_WEIGHTS_BACKUPER=${DISABLE_WEIGHTS_BACKUPER:-${_BACKUPER_OFF}}

# ===========================================================================
# ADVANCED SETTINGS — usually fine as-is.
# ===========================================================================

# Rollout / GRPO knobs.
NUM_ROLLOUT=${NUM_ROLLOUT:-${_NROLLOUT}}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}
SAVE_INTERVAL=${SAVE_INTERVAL:-20}
LR=${LR:-1e-6}
# Stop each turn at the end of a tool call (ReTool multi-turn).
ROLLOUT_STOP=${ROLLOUT_STOP:-"</tool_call>"}
# Auto-resume: --load points at SAVE_DIR, so an interrupted run continues from
# its latest checkpoint (empty on the first run -> starts from HF_CHECKPOINT).
LOAD=${LOAD:-${SAVE_DIR}}
# Save raw rollouts (the replayed-prefix pool for distillation) here.
ROLLOUT_DEBUG_DIR=${ROLLOUT_DEBUG_DIR:-${SAVE_DIR}/rollout_debug}

MEGATRON_ROOT=${MEGATRON_ROOT:-/root/Megatron-LM}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
# ReTool Python tool sandbox.
export TOOL_SANDBOX_BACKEND=${TOOL_SANDBOX_BACKEND:-subprocess}
export TOOL_SANDBOX_JUPYTER_TIMEOUT=${TOOL_SANDBOX_JUPYTER_TIMEOUT:-600}
export TOOL_SANDBOX_CONCURRENCY=${TOOL_SANDBOX_CONCURRENCY:-128}
export TOOL_SANDBOX_MAX_TURNS=${TOOL_SANDBOX_MAX_TURNS:-16}
export TOOL_SANDBOX_MAX_TOOL_CALLS=${TOOL_SANDBOX_MAX_TOOL_CALLS:-16}

# ===========================================================================
# No user-editable settings below this line.
# ===========================================================================

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "${NVLINK_COUNT}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK: ${HAS_NVLINK} (detected ${NVLINK_COUNT} NVLink references)"

mkdir -p "${SAVE_DIR}" "${ROLLOUT_DEBUG_DIR}"
export WANDB_DIR="${SAVE_DIR}"

source "${MODEL_CONFIG}"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --load "${LOAD}"
   --save "${SAVE_DIR}"
   --save-interval "${SAVE_INTERVAL}"
)

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --reward-key score
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
   --save-debug-rollout-data "${ROLLOUT_DEBUG_DIR}/rollout_{rollout_id}.pt"
   --use-dynamic-global-batch-size
   --rollout-stop "${ROLLOUT_STOP}"
)

# No in-training eval — accuracy is measured separately with scripts/eval/math.sh.
EVAL_ARGS=()

PERF_ARGS=(
   --tensor-model-parallel-size "${TP_SIZE}"
   --sequence-parallel
   --pipeline-model-parallel-size "${PP_SIZE}"
   --context-parallel-size "${CP_SIZE}"
   --expert-model-parallel-size "${EP_SIZE}"
   --expert-tensor-parallel-size "${ETP_SIZE}"
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)
if [ "${DISABLE_WEIGHTS_BACKUPER}" = "1" ]; then
   GRPO_ARGS+=(--disable-weights-backuper)
fi

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR}"
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)
if [ "${OPTIMIZER_OFFLOAD}" = "1" ]; then
   OPTIMIZER_ARGS+=(
      --optimizer-cpu-offload
      --overlap-cpu-optimizer-d2h-h2d
      --use-precision-aware-optimizer
   )
fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project reopd
   # --wandb-group teacher-grpo-math
   # --disable-wandb-random-suffix
   # --wandb-key ${WANDB_KEY}
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --log-multi-turn
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
)

CUSTOM_ARGS=(
   --custom-generate-function-path generate_with_retool.generate
   --custom-rm-path generate_with_retool.reward_func
)

export MASTER_ADDR
export no_proxy="127.0.0.1,${MASTER_ADDR}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" \
   --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_ROOT}:${SRC_DIR}:${RELEASE_DIR}:${REPO_DIR}:${SLIME_DIR}\",
    \"PYTHONUNBUFFERED\": \"1\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
    \"TORCHINDUCTOR_CACHE_DIR\": \"${TORCHINDUCTOR_CACHE_DIR}\",
    \"TOOL_SANDBOX_BACKEND\": \"${TOOL_SANDBOX_BACKEND}\",
    \"TOOL_SANDBOX_JUPYTER_TIMEOUT\": \"${TOOL_SANDBOX_JUPYTER_TIMEOUT}\",
    \"TOOL_SANDBOX_CONCURRENCY\": \"${TOOL_SANDBOX_CONCURRENCY}\",
    \"TOOL_SANDBOX_MAX_TURNS\": \"${TOOL_SANDBOX_MAX_TURNS}\",
    \"TOOL_SANDBOX_MAX_TOOL_CALLS\": \"${TOOL_SANDBOX_MAX_TOOL_CALLS}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   --working-dir="${SLIME_DIR}" \
   -- python3 train.py \
   --colocate \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${NUM_GPUS}" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${CUSTOM_ARGS[@]}"
