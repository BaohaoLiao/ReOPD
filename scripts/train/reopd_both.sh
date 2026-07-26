#!/bin/bash
# Stage 3 (student distillation), math + search jointly — ReOPD.
#
# One student is distilled from BOTH stage-2 teachers at once. Each row of the
# merged prefix pool carries metadata.task ("retool" or "search-r1"); the
# trainer routes it to the matching rollout function, reward function and
# frozen teacher, then attaches teacher logprobs for the reverse-KL OPD loss.
#
# Unlike the single-environment ReOPD scripts, the two teachers are NOT started
# as standalone SGLang servers. They are declared as frozen models in the
# --sglang-config, so slime places the actor and both teachers on the same node
# and routes to them by model name (retool_teacher / search_r1_teacher):
#
#     actor            4 GPUs   update_weights: true
#     retool_teacher   2 GPUs   update_weights: false
#     search_r1_teacher 2 GPUs  update_weights: false
#
# The student replays teacher prefixes, so it emits a single turn per sample in
# both environments (TOOL_SANDBOX_MAX_TURNS=1, SEARCH_R1_MAX_TURNS=1).
#
# Required:
#   HF_CHECKPOINT  cold-start (Both_*_SFT) HF checkpoint
#   REF_LOAD       cold-start (Both_*_SFT) torch_dist checkpoint
#   SAVE_DIR       student output dir
#   PROMPT_DATA    the MERGED prefix pool (math rows + search rows in one file);
#                  build the two pools with data/build_prefix_pool_{math,search}.py
#                  and merge them with train/src/prepare_mixed_data.py
#   plus either SGLANG_CONFIG, or both teacher paths so this script can render
#   the config for you:
#     RETOOL_TEACHER_MODEL_PATH     Math_*_SFT-RL teacher (HF format)
#     SEARCH_R1_TEACHER_MODEL_PATH  Search_*_SFT-RL teacher (HF format)
#
# The retrievers are NOT started here (the config already claims all 8 GPUs for
# the actor + teachers). Start them first as in docs/search.md and point
# SEARCH_URL at them; they need only ~5-7 GB per GPU and co-reside fine.
#
# Usage:
#   RETOOL_TEACHER_MODEL_PATH=/path/to/Math_..._SFT-RL/hf \
#   SEARCH_R1_TEACHER_MODEL_PATH=/path/to/Search_..._SFT-RL/hf \
#   HF_CHECKPOINT=/path/to/both_student_hf \
#   REF_LOAD=/path/to/both_student_torch_dist \
#   PROMPT_DATA=/path/to/both_prefix_pool.jsonl \
#   SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve \
#   SAVE_DIR=/path/to/student_run \
#       bash scripts/train/reopd_both.sh

set -ex

unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN

export PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_cache}
export USER="${USER:-user}"
export LOGNAME="${LOGNAME:-$USER}"
export HOME="${HOME:-/tmp}"

export no_proxy="localhost,127.0.0.1,0.0.0.0,${no_proxy:-}"
export NO_PROXY="localhost,127.0.0.1,0.0.0.0,${NO_PROXY:-}"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
   HAS_NVLINK=1
else
   HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
RELEASE_DIR="${REPO_DIR}/train"
SRC_DIR="${RELEASE_DIR}/src"
SLIME_DIR="${REPO_DIR}/third_party/slime"
MEGATRON_ROOT="${MEGATRON_ROOT:-/root/Megatron-LM}"

# --- Student: initialized from the multi-env stage-1 cold start -------------
HF_CHECKPOINT=${HF_CHECKPOINT:?"set HF_CHECKPOINT to the cold-start (Both_*_SFT) HF checkpoint"}
REF_LOAD=${REF_LOAD:?"set REF_LOAD to the cold-start (Both_*_SFT) torch_dist checkpoint"}
SAVE_DIR=${SAVE_DIR:?"set SAVE_DIR to the student output dir"}
ROLLOUT_DEBUG_DIR=${ROLLOUT_DEBUG_DIR:-${SAVE_DIR}/rollout_debug}

# --- Data: the merged (math + search) replayed-prefix pool ------------------
PROMPT_DATA=${PROMPT_DATA:?"set PROMPT_DATA to the merged prefix pool (see train/src/prepare_mixed_data.py)"}

# Set to 1 to wipe SAVE_DIR before training. Off by default so that --load can
# resume an interrupted run; the AOPDE original always wiped.
CLEAN_SAVE_DIR=${CLEAN_SAVE_DIR:-0}
if [ "${CLEAN_SAVE_DIR}" = "1" ]; then
   rm -rf "${SAVE_DIR}"
fi
mkdir -p "${SAVE_DIR}" "${ROLLOUT_DEBUG_DIR}"

# --- STUDENT preset: model config + rotary base -----------------------------
STUDENT=${STUDENT:-qwen3-4b}
case "${STUDENT}" in
    qwen3-4b) _SCONFIG="qwen3-4B-Instruct-2507.sh"; _SOFFLOAD=0; _SROTARY=5000000 ;;
    qwen3-8b) _SCONFIG="qwen3-8B.sh";               _SOFFLOAD=1; _SROTARY=1000000 ;;
    *)
        echo "Unknown STUDENT='${STUDENT}'. Use qwen3-4b or qwen3-8b" >&2
        echo "(or set MODEL_CONFIG / OPTIMIZER_OFFLOAD explicitly)." >&2
        exit 1 ;;
esac
MODEL_CONFIG=${MODEL_CONFIG:-"${REPO_DIR}/scripts/models/${_SCONFIG}"}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-${_SOFFLOAD}}
source "${MODEL_CONFIG}"

# --- Teachers: frozen models inside the actor's SGLang config ---------------
# Provide a ready config with SGLANG_CONFIG, or let this script render one from
# the two teacher checkpoints (template: train/configs/sglang_multiteacher.example.yaml).
ACTOR_ROLLOUT_GPUS=${ACTOR_ROLLOUT_GPUS:-4}
RETOOL_TEACHER_GPUS=${RETOOL_TEACHER_GPUS:-2}
SEARCH_R1_TEACHER_GPUS=${SEARCH_R1_TEACHER_GPUS:-2}
GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-2}

if [ -z "${SGLANG_CONFIG:-}" ]; then
   RETOOL_TEACHER_MODEL_PATH=${RETOOL_TEACHER_MODEL_PATH:?"set RETOOL_TEACHER_MODEL_PATH (math teacher, HF) or pass a ready SGLANG_CONFIG"}
   SEARCH_R1_TEACHER_MODEL_PATH=${SEARCH_R1_TEACHER_MODEL_PATH:?"set SEARCH_R1_TEACHER_MODEL_PATH (search teacher, HF) or pass a ready SGLANG_CONFIG"}
   SGLANG_CONFIG="${SAVE_DIR}/sglang_multiteacher.yaml"
   cat > "${SGLANG_CONFIG}" <<EOF
sglang:
  - name: actor
    update_weights: true
    server_groups:
      - worker_type: regular
        num_gpus: ${ACTOR_ROLLOUT_GPUS}
        num_gpus_per_engine: ${GPUS_PER_ENGINE}

  - name: retool_teacher
    model_path: ${RETOOL_TEACHER_MODEL_PATH}
    update_weights: false
    server_groups:
      - worker_type: regular
        num_gpus: ${RETOOL_TEACHER_GPUS}
        num_gpus_per_engine: ${GPUS_PER_ENGINE}

  - name: search_r1_teacher
    model_path: ${SEARCH_R1_TEACHER_MODEL_PATH}
    update_weights: false
    server_groups:
      - worker_type: regular
        num_gpus: ${SEARCH_R1_TEACHER_GPUS}
        num_gpus_per_engine: ${GPUS_PER_ENGINE}
EOF
   echo "Rendered SGLang multi-teacher config at ${SGLANG_CONFIG}:"
   cat "${SGLANG_CONFIG}"
fi
SGLANG_CONFIG_ARGS=(--sglang-config "${SGLANG_CONFIG}")

# slime asserts that the models in the config sum to --rollout-num-gpus; check it
# here so a mismatch fails immediately with a readable message.
_GPU_SUM=$(( ACTOR_ROLLOUT_GPUS + RETOOL_TEACHER_GPUS + SEARCH_R1_TEACHER_GPUS ))
if [ "${_GPU_SUM}" -ne "${ROLLOUT_NUM_GPUS:-8}" ]; then
   echo "SGLang config uses ${_GPU_SUM} GPUs (actor ${ACTOR_ROLLOUT_GPUS} + retool ${RETOOL_TEACHER_GPUS} + search ${SEARCH_R1_TEACHER_GPUS})" >&2
   echo "but ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-8}. These must be equal." >&2
   exit 1
fi

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --save "${SAVE_DIR}"
   --load "${SAVE_DIR}"
   --save-interval "${SAVE_INTERVAL:-20}"
   --rotary-base "${ROTARY_BASE:-${_SROTARY}}"
)

# The merged pool is a single file; metadata.task routes each row, so this uses
# --prompt-data directly rather than the two-file MixedTaskDataSource.
ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --metadata-key metadata
   --apply-chat-template
   --rollout-shuffle
   --num-rollout "${NUM_ROLLOUT:-200}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-256}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-1}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-8192}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE:-1}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
   --balance-data
   --save-debug-rollout-data "${ROLLOUT_DEBUG_DIR}/rollout_{rollout_id}.pt"
   --use-dynamic-global-batch-size
)

PERF_ARGS=(
   --tensor-model-parallel-size "${TENSOR_MODEL_PARALLEL_SIZE:-2}"
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16400}"
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-opd
   --opd-type sglang
   --opd-kl-coef "${OPD_KL_COEF:-1.0}"
   --use-kl-loss
   --kl-loss-coef "${KL_LOSS_COEF:-0.0}"
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR:-1e-6}"
   --lr-decay-style constant
   --weight-decay "${WEIGHT_DECAY:-0.01}"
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
   --rollout-num-gpus-per-engine "${GPUS_PER_ENGINE}"
   --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.5}"
   "${SGLANG_CONFIG_ARGS[@]}"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
)

CUSTOM_ARGS=(
   --custom-generate-function-path generate_with_multiteacher_opd.generate
   --custom-rm-path generate_with_multiteacher_opd.reward_func
   --custom-reward-post-process-path generate_with_multiteacher_opd.post_process_rewards
)

USE_WANDB=${USE_WANDB:-1}
WANDB_PROJECT=${WANDB_PROJECT:-agentic-opd}
WANDB_GROUP=${WANDB_GROUP:-ReOPD_Both_Qwen3-4B-Instruct-2507}
DISABLE_WANDB_RANDOM_SUFFIX=${DISABLE_WANDB_RANDOM_SUFFIX:-1}
export WANDB_DIR=${WANDB_DIR:-${SAVE_DIR}}

WANDB_ARGS=()
if [[ "${USE_WANDB}" == "1" ]]; then
   WANDB_ARGS+=(--use-wandb)
fi
if [[ -n "${WANDB_PROJECT}" ]]; then
   WANDB_ARGS+=(--wandb-project "${WANDB_PROJECT}")
fi
if [[ -n "${WANDB_GROUP}" ]]; then
   WANDB_ARGS+=(--wandb-group "${WANDB_GROUP}")
fi
if [[ -n "${WANDB_KEY:-}" ]]; then
   WANDB_ARGS+=(--wandb-key "${WANDB_KEY}")
fi
if [[ "${DISABLE_WANDB_RANDOM_SUFFIX}" == "1" ]]; then
   WANDB_ARGS+=(--disable-wandb-random-suffix)
fi

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# ReOPD: one replayed turn per sample in both environments.
export TOOL_SANDBOX_BACKEND=${TOOL_SANDBOX_BACKEND:-subprocess}
export TOOL_SANDBOX_CONCURRENCY=${TOOL_SANDBOX_CONCURRENCY:-64}
export TOOL_SANDBOX_MAX_TURNS=${TOOL_SANDBOX_MAX_TURNS:-1}
export TOOL_SANDBOX_MAX_TOOL_CALLS=${TOOL_SANDBOX_MAX_TOOL_CALLS:-16}
export TOOL_SANDBOX_JUPYTER_TIMEOUT=${TOOL_SANDBOX_JUPYTER_TIMEOUT:-300}
export SEARCH_URL=${SEARCH_URL:-"http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve"}
export SEARCH_R1_MAX_TURNS=${SEARCH_R1_MAX_TURNS:-1}

# Teacher routing by model name (matches the names in the SGLang config).
export RETOOL_TEACHER_MODEL_NAME=${RETOOL_TEACHER_MODEL_NAME:-retool_teacher}
export SEARCH_R1_TEACHER_MODEL_NAME=${SEARCH_R1_TEACHER_MODEL_NAME:-search_r1_teacher}

# Set to 0 for pure OPD with task rewards logged only.
export MULTITEACHER_OPD_USE_TASK_REWARD=${MULTITEACHER_OPD_USE_TASK_REWARD:-0}

RAY_NUM_GPUS=${RAY_NUM_GPUS:-8}
ACTOR_NUM_GPUS_PER_NODE=${ACTOR_NUM_GPUS_PER_NODE:-8}
ROLLOUT_NUM_GPUS=${ROLLOUT_NUM_GPUS:-8}

ulimit -n 1048576 2>/dev/null || ulimit -n 65536 2>/dev/null || true
ulimit -u 65536 2>/dev/null || true
echo "[reopd] ulimit -n=$(ulimit -n)  ulimit -u=$(ulimit -u)"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${RAY_NUM_GPUS}" --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_ROOT}:${SRC_DIR}:${RELEASE_DIR}:${REPO_DIR}:${SLIME_DIR}\",
    \"PYTHONUNBUFFERED\": \"1\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"HF_HUB_OFFLINE\": \"1\",
    \"TRANSFORMERS_OFFLINE\": \"1\",
    \"TOOL_SANDBOX_BACKEND\": \"${TOOL_SANDBOX_BACKEND}\",
    \"TOOL_SANDBOX_CONCURRENCY\": \"${TOOL_SANDBOX_CONCURRENCY}\",
    \"TOOL_SANDBOX_MAX_TURNS\": \"${TOOL_SANDBOX_MAX_TURNS}\",
    \"TOOL_SANDBOX_MAX_TOOL_CALLS\": \"${TOOL_SANDBOX_MAX_TOOL_CALLS}\",
    \"TOOL_SANDBOX_JUPYTER_TIMEOUT\": \"${TOOL_SANDBOX_JUPYTER_TIMEOUT}\",
    \"SEARCH_URL\": \"${SEARCH_URL}\",
    \"SEARCH_R1_MAX_TURNS\": \"${SEARCH_R1_MAX_TURNS}\",
    \"RETOOL_TEACHER_MODEL_NAME\": \"${RETOOL_TEACHER_MODEL_NAME}\",
    \"SEARCH_R1_TEACHER_MODEL_NAME\": \"${SEARCH_R1_TEACHER_MODEL_NAME}\",
    \"MULTITEACHER_OPD_USE_TASK_REWARD\": \"${MULTITEACHER_OPD_USE_TASK_REWARD}\",
    \"TORCHINDUCTOR_CACHE_DIR\": \"${TORCHINDUCTOR_CACHE_DIR}\",
    \"WANDB_DIR\": \"${WANDB_DIR}\",
    \"USER\": \"${USER}\",
    \"LOGNAME\": \"${LOGNAME}\",
    \"HOME\": \"${HOME}\",
    \"no_proxy\": \"${no_proxy:-}\",
    \"NO_PROXY\": \"${NO_PROXY:-}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   --working-dir="${SLIME_DIR}" \
   -- python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}" \
   --rollout-num-gpus "${ROLLOUT_NUM_GPUS}" \
   --colocate \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${CUSTOM_ARGS[@]}"
