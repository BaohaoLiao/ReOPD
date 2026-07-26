#!/bin/bash
# Stage 2 (teacher GRPO), search (Search-R1): RL-train the teacher, initialized
# from the stage-1 cold-start model. The on-policy rollouts saved here become the
# replayed-prefix pool for student distillation (stage 3).
#
# This single entry point (like scripts/eval/search.sh):
#   1. Starts the local dense retrieval servers (e5 + wiki-18) and waits for them.
#   2. Runs teacher GRPO with those retrievers as the search backend.
#   3. Shuts the retrievers down on exit.
#
# Prereq: re-materialize the cold-start checkpoint into a clean HF + torch_dist
# pair (see README "Teacher GRPO"): convert_torch_dist_to_hf.sh then
# convert_hf_to_torch_dist.sh; point HF_CHECKPOINT / REF_LOAD at them.
#
# RL prompts (NQ + HotpotQA):
#   hf download baohao/search-train --repo-type dataset --local-dir /path/to/rl_data
#
# DATA_DIR must hold e5_Flat.index and wiki-18.jsonl; get them with
# (see docs/search.md#retriever-index-and-corpus; needs ~132 GB):
#   python eval/search/local_dense_retriever/download.py --save_path $DATA_DIR
#   cat $DATA_DIR/part_* > $DATA_DIR/e5_Flat.index
#   gzip -d $DATA_DIR/wiki-18.jsonl.gz
#
# Pick the base model with MODEL (default qwen3-4b), which sets the slime config,
# parallelism, and RL rollout-engine / memory automatically:
#   qwen3-4b -> qwen3-4B-Instruct-2507.sh  TP2  2 GPUs/engine  mem 0.6
#   qwen3-8b -> qwen3-8B.sh                TP4  4 GPUs/engine  mem 0.5  (Qwen3-8B-Base)
# (the paper uses no MoE teacher for search)
#
# Usage:
#   MODEL=qwen3-4b \
#   HF_CHECKPOINT=/path/to/sft_hf \
#   REF_LOAD=/path/to/sft_torch_dist \
#   PROMPT_DATA=/path/to/rl_data/train.parquet \
#   DATA_DIR=/path/to/search_data \
#   SAVE_DIR=/path/to/teacher_run \
#       bash scripts/train/teacher_grpo_search.sh
#
# Already have retrievers running? Skip launching them:
#   START_RETRIEVER=0 SEARCH_URL=http://127.0.0.1:8000/retrieve bash ...
#
# GPUs: the retrievers and the training job share the same 8 GPUs. Two retrieval
# servers span GPUs 0-3 and 4-7 (~5-7 GB each), and training/rollout also runs on
# all 8 — SGLANG_MEM_FRACTION_STATIC (0.5-0.6) leaves the retrievers their room.
#
# No in-training eval; final accuracy is measured separately with
# scripts/eval/search.sh. Any preset value can be overridden, e.g. TP_SIZE=4.

set -ex

export PYTHONUNBUFFERED=1
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_cache}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
RELEASE_DIR="${REPO_DIR}/train"
SRC_DIR="${RELEASE_DIR}/src"
SLIME_DIR="${REPO_DIR}/third_party/slime"
# TIS (truncated-importance-sampling) helper ships in the slime examples.
TIS_DIR="${SLIME_DIR}/examples"
MIS_CONFIG="${TIS_DIR}/train_infer_mismatch_helper/mis.yaml"

# ===========================================================================
# KEY SETTINGS — what you most likely need to change.
# ===========================================================================

# --- Model preset (config + parallelism + rollout engine / memory) ----------
# The paper's search teachers are the dense 4B / 8B models (no MoE teacher for
# search); each preset carries the parallelism and rollout settings we used.
MODEL=${MODEL:-qwen3-4b}
case "${MODEL}" in
    qwen3-4b)
        _MODEL_CONFIG="qwen3-4B-Instruct-2507.sh"
        _TP=2; _EP=1; _OFFLOAD=0; _ENGINE=2; _MEM=0.6; _MAXTOK=9216 ;;
    qwen3-8b)
        _MODEL_CONFIG="qwen3-8B.sh"
        _TP=4; _EP=1; _OFFLOAD=0; _ENGINE=4; _MEM=0.5; _MAXTOK=9216 ;;
    *)
        echo "Unknown MODEL='${MODEL}'. Use qwen3-4b or qwen3-8b" >&2
        echo "(or set MODEL_CONFIG/TP_SIZE/EP_SIZE/OPTIMIZER_OFFLOAD explicitly)." >&2
        exit 1 ;;
esac
MODEL_CONFIG=${MODEL_CONFIG:-"${REPO_DIR}/scripts/models/${_MODEL_CONFIG}"}

# --- Checkpoints (the cold-start round-trip outputs) ------------------------
HF_CHECKPOINT=${HF_CHECKPOINT:?"set HF_CHECKPOINT to the cold-start HF checkpoint"}
REF_LOAD=${REF_LOAD:?"set REF_LOAD to the cold-start torch_dist checkpoint"}
SAVE_DIR=${SAVE_DIR:?"set SAVE_DIR to the teacher output dir"}

# --- Data -------------------------------------------------------------------
PROMPT_DATA=${PROMPT_DATA:?"set PROMPT_DATA to the RL prompt parquet (baohao/search-train)"}

# --- Retriever --------------------------------------------------------------
# Directory with e5_Flat.index and wiki-18.jsonl (see docs/search.md).
DATA_DIR=${DATA_DIR:-}
# Set to 0 if the retrievers are already running (then also set SEARCH_URL).
START_RETRIEVER=${START_RETRIEVER:-1}
# Comma-separated retriever URLs; auto-derived from RETRIEVER_PORTS when empty.
SEARCH_URL=${SEARCH_URL:-}
# The retriever runs in its own conda env (faiss-gpu etc., see docs/search.md).
# Set RETRIEVER_CONDA_ENV="" to reuse the current environment instead.
RETRIEVER_CONDA_ENV=${RETRIEVER_CONDA_ENV:-retriever}
RETRIEVER_PATH=${RETRIEVER_PATH:-intfloat/e5-base-v2}
# One retrieval server per GPU group / port pair.
RETRIEVER_GPU_GROUPS=${RETRIEVER_GPU_GROUPS:-"0,1,2,3 4,5,6,7"}
RETRIEVER_PORTS=${RETRIEVER_PORTS:-"8000 8001"}
SEARCH_R1_MAX_TURNS=${SEARCH_R1_MAX_TURNS:-4}

# --- GPUs / parallelism (defaults from the MODEL preset) --------------------
NUM_GPUS=${NUM_GPUS:-8}
TP_SIZE=${TP_SIZE:-${_TP}}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
EP_SIZE=${EP_SIZE:-${_EP}}
ETP_SIZE=${ETP_SIZE:-1}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-${_MAXTOK}}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-${_OFFLOAD}}
ROLLOUT_NUM_GPUS_PER_ENGINE=${ROLLOUT_NUM_GPUS_PER_ENGINE:-${_ENGINE}}
SGLANG_MEM_FRACTION_STATIC=${SGLANG_MEM_FRACTION_STATIC:-${_MEM}}

# ===========================================================================
# ADVANCED SETTINGS — usually fine as-is.
# ===========================================================================

# Rollout / GRPO knobs.
NUM_ROLLOUT=${NUM_ROLLOUT:-3000}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-128}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-4}
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-4096}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-512}
SAVE_INTERVAL=${SAVE_INTERVAL:-20}
LR=${LR:-1e-6}
# TIS (truncated importance sampling) corrects train/infer mismatch; on by default.
USE_TIS=${USE_TIS:-1}
# Save raw rollouts (the replayed-prefix pool for distillation) here.
ROLLOUT_DEBUG_DIR=${ROLLOUT_DEBUG_DIR:-${SAVE_DIR}/rollout_debug}

# Retriever knobs.
RETRIEVER_CONDA_SH=${RETRIEVER_CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}
INDEX_FILE=${INDEX_FILE:-${DATA_DIR}/e5_Flat.index}
CORPUS_FILE=${CORPUS_FILE:-${DATA_DIR}/wiki-18.jsonl}
RETRIEVER_NAME=${RETRIEVER_NAME:-e5}
RETRIEVER_WAIT_HOST=${RETRIEVER_WAIT_HOST:-127.0.0.1}
RETRIEVER_TOPK=${RETRIEVER_TOPK:-3}
RETRIEVER_WAIT_TIMEOUT=${RETRIEVER_WAIT_TIMEOUT:-1800}
LOG_DIR=${LOG_DIR:-${SAVE_DIR}/logs}
# Kill the retrievers we started when this script exits.
CLEANUP_ON_EXIT=${CLEANUP_ON_EXIT:-1}

MEGATRON_ROOT=${MEGATRON_ROOT:-/root/Megatron-LM}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}

# ===========================================================================
# No user-editable settings below this line.
# ===========================================================================

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "${NVLINK_COUNT}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK: ${HAS_NVLINK} (detected ${NVLINK_COUNT} NVLink references)"

mkdir -p "${SAVE_DIR}" "${ROLLOUT_DEBUG_DIR}" "${LOG_DIR}"
export WANDB_DIR="${SAVE_DIR}"

# --- retriever lifecycle ----------------------------------------------------
PIDS=()

cleanup() {
    status=$?
    trap - EXIT INT TERM
    if [ "${CLEANUP_ON_EXIT}" = "1" ]; then
        for pid in "${PIDS[@]:-}"; do
            if kill -0 "${pid}" >/dev/null 2>&1; then
                kill "${pid}" >/dev/null 2>&1 || true
            fi
        done
    fi
    exit "${status}"
}
trap cleanup EXIT INT TERM

wait_for_tcp() {
    local host=$1 port=$2 timeout=$3 name=$4 pid=${5:-}
    local deadline=$((SECONDS + timeout))
    while [ "${SECONDS}" -lt "${deadline}" ]; do
        if (echo >"/dev/tcp/${host}/${port}") >/dev/null 2>&1; then
            echo "${name} is reachable at ${host}:${port}"
            return 0
        fi
        if [ -n "${pid}" ] && ! kill -0 "${pid}" >/dev/null 2>&1; then
            echo "${name} process ${pid} exited before ${host}:${port} became reachable" >&2
            return 1
        fi
        sleep 5
    done
    echo "Timed out waiting for ${name} at ${host}:${port} after ${timeout}s" >&2
    return 1
}

join_retriever_urls() {
    local urls=() port
    for port in "$@"; do
        urls+=("http://${RETRIEVER_WAIT_HOST}:${port}/retrieve")
    done
    local IFS=,
    echo "${urls[*]}"
}

start_retrievers() {
    if [ ! -f "${INDEX_FILE}" ] || [ ! -f "${CORPUS_FILE}" ]; then
        echo "Retriever index/corpus not found (${INDEX_FILE}, ${CORPUS_FILE})." >&2
        echo "Set DATA_DIR to the dir holding e5_Flat.index and wiki-18.jsonl; see" >&2
        echo "docs/search.md for how to download and assemble them, or set" >&2
        echo "INDEX_FILE/CORPUS_FILE directly (or pass START_RETRIEVER=0)." >&2
        exit 1
    fi
    read -r -a gpu_groups <<< "${RETRIEVER_GPU_GROUPS}"
    read -r -a ports <<< "${RETRIEVER_PORTS}"
    if [ "${#gpu_groups[@]}" -ne "${#ports[@]}" ]; then
        echo "RETRIEVER_GPU_GROUPS and RETRIEVER_PORTS must have the same number of entries" >&2
        exit 1
    fi
    local retriever_pids=()
    for i in "${!gpu_groups[@]}"; do
        local gpus="${gpu_groups[$i]}" port="${ports[$i]}"
        local log_file="${LOG_DIR}/retrieval_server_gpus_${gpus//,/}_port_${port}.log"
        echo "Starting retrieval server on GPUs ${gpus}, port ${port}; log: ${log_file}"
        (
            if [ -n "${RETRIEVER_CONDA_ENV}" ]; then
                source "${RETRIEVER_CONDA_SH}"
                conda activate "${RETRIEVER_CONDA_ENV}"
                export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"
            fi
            export CUDA_LAUNCH_BLOCKING=1
            exec env CUDA_VISIBLE_DEVICES="${gpus}" python "${REPO_DIR}/eval/search/local_dense_retriever/retrieval_server.py" \
                --index_path "${INDEX_FILE}" \
                --corpus_path "${CORPUS_FILE}" \
                --topk "${RETRIEVER_TOPK}" \
                --retriever_name "${RETRIEVER_NAME}" \
                --retriever_model "${RETRIEVER_PATH}" \
                --faiss_gpu \
                --port "${port}"
        ) >"${log_file}" 2>&1 &
        local pid=$!
        PIDS+=("${pid}")
        retriever_pids+=("${pid}")
    done
    for i in "${!ports[@]}"; do
        wait_for_tcp "${RETRIEVER_WAIT_HOST}" "${ports[$i]}" "${RETRIEVER_WAIT_TIMEOUT}" "retriever" "${retriever_pids[$i]}"
    done
    if [ -z "${SEARCH_URL}" ]; then
        SEARCH_URL="$(join_retriever_urls "${ports[@]}")"
    fi
}

if [ "${START_RETRIEVER}" = "1" ]; then
    start_retrievers
elif [ -z "${SEARCH_URL}" ]; then
    read -r -a ports <<< "${RETRIEVER_PORTS}"
    SEARCH_URL="$(join_retriever_urls "${ports[@]}")"
fi
echo "Using SEARCH_URL=${SEARCH_URL}"

source "${MODEL_CONFIG}"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --save "${SAVE_DIR}"
   --save-interval "${SAVE_INTERVAL}"
)

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key reward_model
   --apply-chat-template
   --rollout-shuffle
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-temperature "${ROLLOUT_TEMPERATURE}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
   --save-debug-rollout-data "${ROLLOUT_DEBUG_DIR}/rollout_{rollout_id}.pt"
   --use-dynamic-global-batch-size
)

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
if [ "${USE_TIS}" = "1" ]; then
   GRPO_ARGS+=(--use-tis)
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
   # --wandb-group teacher-grpo-search
   # --disable-wandb-random-suffix
   # --wandb-key ${WANDB_KEY}
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
)

CUSTOM_ARGS=(
   --custom-generate-function-path generate_with_search.generate
   --custom-rm-path generate_with_search.reward_func
)
if [ "${USE_TIS}" = "1" ]; then
   CUSTOM_ARGS+=(
      --custom-config-path "${MIS_CONFIG}"
      --custom-tis-function-path train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
   )
fi

export MASTER_ADDR
export no_proxy="127.0.0.1,${MASTER_ADDR}"

ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" \
   --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_ROOT}:${SRC_DIR}:${RELEASE_DIR}:${REPO_DIR}:${TIS_DIR}:${SLIME_DIR}\",
    \"PYTHONUNBUFFERED\": \"1\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
    \"TORCHINDUCTOR_CACHE_DIR\": \"${TORCHINDUCTOR_CACHE_DIR}\",
    \"SEARCH_URL\": \"${SEARCH_URL}\",
    \"SEARCH_R1_MAX_TURNS\": \"${SEARCH_R1_MAX_TURNS}\"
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
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${CUSTOM_ARGS[@]}"
