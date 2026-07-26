#!/bin/bash
# The single entry point for math (ReTool) evaluation:
#   1. Convert Megatron torch_dist checkpoints to HF format (skipped for
#      checkpoints that are already HF, i.e. contain config.json).
#   2. Serve each HF checkpoint with SGLang.
#   3. Run eval/math/eval.py over multiple benchmarks
#      (aime24 aime25 amc23 minerva_math olympiadbench math500 by default).
#
# Usage:
#   # Megatron torch_dist checkpoints from a training run:
#   RUN_DIR=/path/to/run ORIGIN_HF_DIR=/path/to/base_hf \
#       bash scripts/eval/math.sh iter_0000199 iter_0000219
#
#   CHECKPOINTS="iter_0000199 iter_0000219" \
#   RUN_DIR=/path/to/run ORIGIN_HF_DIR=/path/to/base_hf \
#       bash scripts/eval/math.sh
#
#   # A ready HF checkpoint (no conversion, no RUN_DIR/ORIGIN_HF_DIR needed):
#   DATASETS="aime24" bash scripts/eval/math.sh /path/to/hf_model
#
# Checkpoint arguments may be absolute directories or names relative to
# RUN_DIR. A directory containing config.json is treated as HF and served
# directly; otherwise it is converted into <checkpoint>/hf first.
#
# Required for torch_dist checkpoints only:
#   RUN_DIR        Training run directory containing iter_* checkpoints
#                  (not needed if all checkpoints are absolute paths).
#   ORIGIN_HF_DIR  Original HF checkpoint of the same architecture, used as
#                  the config/tokenizer donor for torch_dist -> HF conversion.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"

# ===========================================================================
# KEY SETTINGS — what you most likely need to change.
# Every variable is env-overridable, e.g.:
#   DP_SIZE=4 DATASETS="aime24" bash scripts/eval/math.sh ...
# ===========================================================================

# --- What to evaluate -------------------------------------------------------
# Checkpoints are given as CLI arguments or via CHECKPOINTS="iter_A iter_B".
# Training run dir with iter_* checkpoints (for relative checkpoint names):
RUN_DIR=${RUN_DIR:-}
# Config/tokenizer donor for torch_dist -> HF conversion (torch_dist only):
ORIGIN_HF_DIR=${ORIGIN_HF_DIR:-}

# --- Benchmarks -------------------------------------------------------------
# HF namespace or local directory holding the benchmark datasets, passed to
# eval.py as "${DATA_ROOT}/${dataset}" (e.g. baohao/aime24):
DATA_ROOT=${DATA_ROOT:-baohao}
DATASETS=${DATASETS:-"aime24 aime25 amc23 minerva_math olympiadbench math500"}
# Samples per prompt: harder/smaller benchmarks get more samples.
NUM_SAMPLES_HARD=${NUM_SAMPLES_HARD:-8}    # aime24, aime25, amc23
NUM_SAMPLES_OTHER=${NUM_SAMPLES_OTHER:-4}  # everything else

# --- GPUs / server ----------------------------------------------------------
# Total GPUs used = TP_SIZE * DP_SIZE; restrict with SGLANG_CUDA_VISIBLE_DEVICES.
TP_SIZE=${TP_SIZE:-1}
DP_SIZE=${DP_SIZE:-8}
SGLANG_CUDA_VISIBLE_DEVICES=${SGLANG_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}
PORT=${PORT:-30000}

# --- Outputs ----------------------------------------------------------------
# Root for eval outputs (<root>/<dataset>/{results.jsonl,summary.json});
# defaults to each checkpoint dir.
EVAL_OUTPUT_ROOT=${EVAL_OUTPUT_ROOT:-}

# ===========================================================================
# ADVANCED SETTINGS — usually fine as-is.
# ===========================================================================

# Conversion knobs.
FORCE_CONVERT=${FORCE_CONVERT:-0}
SKIP_CONVERT=${SKIP_CONVERT:-0}

# SGLang server knobs.
BIND_HOST=${BIND_HOST:-0.0.0.0}
EVAL_HOST=${EVAL_HOST:-127.0.0.1}
ENABLE_DP_ATTENTION=${ENABLE_DP_ATTENTION:-0}
MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.8}
CHUNKED_PREFILL_SIZE=${CHUNKED_PREFILL_SIZE:-2048}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-128}
SCHEDULE_CONSERVATIVENESS=${SCHEDULE_CONSERVATIVENESS:-0.3}
DISABLE_RADIX_CACHE=${DISABLE_RADIX_CACHE:-1}
SERVER_WAIT_TIMEOUT=${SERVER_WAIT_TIMEOUT:-900}
SERVER_LOG_DIR=${SERVER_LOG_DIR:-/tmp}
EXTRA_SGLANG_ARGS=${EXTRA_SGLANG_ARGS:-""}

# Eval knobs.
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-16384}
SAMPLE_TIMEOUT=${SAMPLE_TIMEOUT:-600}
MAX_CONCURRENT=${MAX_CONCURRENT:-128}
RESUME=${RESUME:-1}
PRINT_TURNS=${PRINT_TURNS:-1}
DEBUG_TRACE=${DEBUG_TRACE:-1}

# ===========================================================================
# No user-editable settings below this line.
# ===========================================================================

# If no positional checkpoints are supplied, split CHECKPOINTS by whitespace.
if [ "$#" -gt 0 ]; then
    CHECKPOINT_LIST=("$@")
elif [ -n "${CHECKPOINTS:-}" ]; then
    # shellcheck disable=SC2206
    CHECKPOINT_LIST=(${CHECKPOINTS})
else
    echo "No checkpoints given. Pass them as arguments or set CHECKPOINTS." >&2
    exit 1
fi

# shellcheck disable=SC2206
DATASET_LIST=(${DATASETS})

# Defensive env so SGLang/torch don't crash on missing pwd entries
# (e.g. container UIDs absent from /etc/passwd).
export USER=${USER:-user}
export LOGNAME=${LOGNAME:-$USER}
export HOME=${HOME:-/tmp}

# Python tool sandbox used by the ReTool rollouts during eval.
export TOOL_SANDBOX_BACKEND=${TOOL_SANDBOX_BACKEND:-subprocess}
export TOOL_SANDBOX_CONCURRENCY=${TOOL_SANDBOX_CONCURRENCY:-128}
export TOOL_SANDBOX_JUPYTER_TIMEOUT=${TOOL_SANDBOX_JUPYTER_TIMEOUT:-60}

# Make sure localhost traffic bypasses any corporate http(s) proxy.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1,0.0.0.0,${BIND_HOST},${EVAL_HOST}"
export no_proxy="${NO_PROXY}"

SGLANG_PID=""

resolve_checkpoint_dir() {
    local checkpoint="$1"
    if [[ "${checkpoint}" = /* ]]; then
        printf '%s\n' "${checkpoint}"
    else
        if [ -z "${RUN_DIR}" ]; then
            echo "RUN_DIR must be set to resolve relative checkpoint '${checkpoint}'" >&2
            exit 1
        fi
        printf '%s/%s\n' "${RUN_DIR}" "${checkpoint}"
    fi
}

stop_sglang_server() {
    if [ -n "${SGLANG_PID:-}" ]; then
        kill "${SGLANG_PID}" 2>/dev/null || true
        wait "${SGLANG_PID}" 2>/dev/null || true
        SGLANG_PID=""
        sleep 5
    fi
}
trap stop_sglang_server EXIT

convert_checkpoint() {
    local checkpoint_dir="$1"
    local hf_dir="$2"
    if [ "${SKIP_CONVERT}" = "1" ]; then
        echo "Skipping conversion because SKIP_CONVERT=1: ${checkpoint_dir}"
        return
    fi
    if [ "${FORCE_CONVERT}" != "1" ] && [ -f "${hf_dir}/config.json" ]; then
        echo "HF checkpoint already exists, skipping conversion: ${hf_dir}"
        return
    fi
    if [ -z "${ORIGIN_HF_DIR}" ]; then
        echo "ORIGIN_HF_DIR must be set for torch_dist -> HF conversion" >&2
        exit 1
    fi
    python "${REPO_ROOT}/tools/convert_torch_dist_to_hf.py" \
        --input-dir "${checkpoint_dir}" \
        --output-dir "${hf_dir}" \
        --origin-hf-dir "${ORIGIN_HF_DIR}"
}

start_sglang_server() {
    local model_path="$1"
    local checkpoint_name="$2"
    local server_log="${SERVER_LOG_DIR}/sglang_eval_${checkpoint_name}_${PORT}.log"
    stop_sglang_server
    mkdir -p "${SERVER_LOG_DIR}"
    CMD=(
        python3 -m sglang.launch_server
        --model-path "${model_path}"
        --host "${BIND_HOST}"
        --port "${PORT}"
        --tp "${TP_SIZE}"
        --dp "${DP_SIZE}"
        --mem-fraction-static "${MEM_FRACTION_STATIC}"
        --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
        --max-running-requests "${MAX_RUNNING_REQUESTS}"
        --schedule-conservativeness "${SCHEDULE_CONSERVATIVENESS}"
        --trust-remote-code
    )
    if [ "${ENABLE_DP_ATTENTION}" = "1" ]; then
        CMD+=(--enable-dp-attention)
    fi
    if [ "${DISABLE_RADIX_CACHE}" = "1" ]; then
        CMD+=(--disable-radix-cache)
    fi
    if [ -n "${EXTRA_SGLANG_ARGS}" ]; then
        # shellcheck disable=SC2206
        CMD+=(${EXTRA_SGLANG_ARGS})
    fi
    echo "Launching SGLang for ${model_path}. Log: ${server_log}"
    (
        if [ -n "${SGLANG_CUDA_VISIBLE_DEVICES}" ]; then
            export CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_VISIBLE_DEVICES}"
        fi
        # SGLang spawns TP workers via multiprocessing "spawn"; each child
        # chdirs into the parent cwd, so move somewhere always accessible.
        cd /tmp
        exec "${CMD[@]}"
    ) > "${server_log}" 2>&1 &
    SGLANG_PID=$!
    local deadline=$((SECONDS + SERVER_WAIT_TIMEOUT))
    until curl -sf --noproxy '*' "http://${EVAL_HOST}:${PORT}/health_generate" > /dev/null; do
        if ! kill -0 "${SGLANG_PID}" 2>/dev/null; then
            echo "SGLang server exited early. Last log lines:"
            tail -n 80 "${server_log}" || true
            return 1
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            echo "Timed out waiting for SGLang server on ${EVAL_HOST}:${PORT}. Last log lines:"
            tail -n 80 "${server_log}" || true
            return 1
        fi
        echo "Waiting for SGLang server on ${EVAL_HOST}:${PORT}..."
        tail -n 10 "${server_log}" || true
        sleep 5
    done
    curl --noproxy '*' "http://${EVAL_HOST}:${PORT}/get_model_info" || true
    echo "SGLang server is ready on ${EVAL_HOST}:${PORT}"
}

num_samples_for_dataset() {
    local dataset="$1"
    case "${dataset}" in
        aime24|aime25|amc23)
            printf '%s\n' "${NUM_SAMPLES_HARD}"
            ;;
        *)
            printf '%s\n' "${NUM_SAMPLES_OTHER}"
            ;;
    esac
}

run_eval_dataset() {
    local model_path="$1"
    local output_root="$2"
    local dataset="$3"
    local dataset_num_samples
    dataset_num_samples="$(num_samples_for_dataset "${dataset}")"
    local output_dir_ds="${output_root}/${dataset}"
    mkdir -p "${output_dir_ds}"
    EVAL_CMD=(
        python "${REPO_ROOT}/eval/math/eval.py"
        --model-path "${model_path}"
        --dataset "${DATA_ROOT}/${dataset}"
        --num-samples "${dataset_num_samples}"
        --max-new-tokens "${MAX_NEW_TOKENS}"
        --temperature 1.0
        --top-p 1.0
        --host "${EVAL_HOST}"
        --port "${PORT}"
        --server-wait-timeout "${SERVER_WAIT_TIMEOUT}"
        --max-concurrent "${MAX_CONCURRENT}"
        --output "${output_dir_ds}/results.jsonl"
        --summary-output "${output_dir_ds}/summary.json"
        --sample-timeout "${SAMPLE_TIMEOUT}"
    )
    if [ "${PRINT_TURNS}" = "1" ]; then
        EVAL_CMD+=(--print-turns)
    fi
    if [ "${DEBUG_TRACE}" = "1" ]; then
        EVAL_CMD+=(--debug-trace)
    fi
    if [ "${RESUME}" = "1" ]; then
        EVAL_CMD+=(--resume)
    fi
    "${EVAL_CMD[@]}"
}

for checkpoint in "${CHECKPOINT_LIST[@]}"; do
    CHECKPOINT_DIR="$(resolve_checkpoint_dir "${checkpoint}")"
    CHECKPOINT_NAME="$(basename "${CHECKPOINT_DIR}")"
    OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-${CHECKPOINT_DIR}}"
    if [ ! -d "${CHECKPOINT_DIR}" ]; then
        echo "Checkpoint directory does not exist: ${CHECKPOINT_DIR}"
        exit 1
    fi
    if [ -f "${CHECKPOINT_DIR}/config.json" ]; then
        # Already an HF checkpoint: serve it directly.
        HF_DIR="${CHECKPOINT_DIR}"
    else
        HF_DIR="${CHECKPOINT_DIR}/hf"
        convert_checkpoint "${CHECKPOINT_DIR}" "${HF_DIR}"
    fi
    start_sglang_server "${HF_DIR}" "${CHECKPOINT_NAME}"
    for dataset in "${DATASET_LIST[@]}"; do
        run_eval_dataset "${HF_DIR}" "${OUTPUT_ROOT}" "${dataset}"
    done
    stop_sglang_server
done
