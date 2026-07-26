#!/bin/bash
# Convert every base model used in the paper from HuggingFace to the Megatron
# torch_dist format (the --ref-load / REF_LOAD that slime trains from).
#
# Provide the HF checkpoint dir for each model you want to convert; unset ones
# are skipped. Each is written to <hf_dir>/torch_dist by default (override the
# corresponding *_SAVE var). HF paths may be local dirs or hub ids
# (e.g. Qwen/Qwen3-8B-Base) — hub ids are downloaded first.
#
# Usage:
#   QWEN3_4B_HF=/path/to/Qwen3-4B-Instruct-2507 \
#   QWEN3_8B_HF=/path/to/Qwen3-8B-Base \
#   QWEN3_30B_HF=/path/to/Qwen3-30B-A3B-Instruct-2507 \
#       bash scripts/train/convert_all_to_torch_dist.sh
#
# The models and their configs (scripts/models/):
#   Qwen3-4B-Instruct-2507        -> qwen3-4B-Instruct-2507.sh    (student)
#   Qwen3-8B-Base                 -> qwen3-8B.sh                  (student)
#   Qwen3-30B-A3B-Instruct-2507   -> qwen3-30B-A3B-Instruct-2507.sh (teacher)
#
# Note on Qwen3-8B-Base: the 8B student is SFT'd from Qwen3-8B-Base, which has no
# chat template. To keep everything in the same non-thinking format as the
# Instruct-2507 models, we give it the tokenizer_config.json (chat template) from
# Qwen3-4B-Instruct-2507 before SFT. This script does that copy automatically when
# both QWEN3_8B_HF and QWEN3_4B_HF are set; override the source with
# QWEN3_8B_TOKENIZER_FROM, or skip it with COPY_NONTHINKING_TOKENIZER=0.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
CONVERT="${SCRIPT_DIR}/convert_hf_to_torch_dist.sh"

# --- HF checkpoints (set the ones you want; unset = skipped) ----------------
QWEN3_4B_HF=${QWEN3_4B_HF:-}
QWEN3_8B_HF=${QWEN3_8B_HF:-}
QWEN3_30B_HF=${QWEN3_30B_HF:-}

# --- Qwen3-8B non-thinking tokenizer ----------------------------------------
# Force Qwen3-8B into non-thinking mode by copying the chat template from
# Qwen3-4B-Instruct-2507 (defaults to QWEN3_4B_HF).
COPY_NONTHINKING_TOKENIZER=${COPY_NONTHINKING_TOKENIZER:-1}
QWEN3_8B_TOKENIZER_FROM=${QWEN3_8B_TOKENIZER_FROM:-${QWEN3_4B_HF}}

# --- Output dirs (default: <hf_dir>/torch_dist) -----------------------------
QWEN3_4B_SAVE=${QWEN3_4B_SAVE:-${QWEN3_4B_HF:+${QWEN3_4B_HF}/torch_dist}}
QWEN3_8B_SAVE=${QWEN3_8B_SAVE:-${QWEN3_8B_HF:+${QWEN3_8B_HF}/torch_dist}}
QWEN3_30B_SAVE=${QWEN3_30B_SAVE:-${QWEN3_30B_HF:+${QWEN3_30B_HF}/torch_dist}}

if [ -z "${QWEN3_4B_HF}" ] && [ -z "${QWEN3_8B_HF}" ] && [ -z "${QWEN3_30B_HF}" ]; then
    echo "Nothing to convert. Set at least one of:" >&2
    echo "  QWEN3_4B_HF   /path/to/Qwen3-4B-Instruct-2507" >&2
    echo "  QWEN3_8B_HF   /path/to/Qwen3-8B-Base" >&2
    echo "  QWEN3_30B_HF  /path/to/Qwen3-30B-A3B-Instruct-2507" >&2
    exit 1
fi

convert_one() {
    local name="$1" config="$2" hf="$3" save="$4"
    if [ -z "${hf}" ]; then
        echo "== skip ${name} (HF path not set) =="
        return
    fi
    echo "== convert ${name}: ${hf} -> ${save} =="
    MODEL_CONFIG="${SCRIPT_DIR}/../models/${config}" \
    HF_CHECKPOINT="${hf}" \
    SAVE="${save}" \
        bash "${CONVERT}"
}

# Qwen3-8B: swap in the non-thinking tokenizer_config.json before conversion/SFT.
if [ -n "${QWEN3_8B_HF}" ] && [ "${COPY_NONTHINKING_TOKENIZER}" = "1" ]; then
    src="${QWEN3_8B_TOKENIZER_FROM}/tokenizer_config.json"
    if [ -z "${QWEN3_8B_TOKENIZER_FROM}" ]; then
        echo "COPY_NONTHINKING_TOKENIZER=1 but no source set." >&2
        echo "Set QWEN3_4B_HF or QWEN3_8B_TOKENIZER_FROM, or pass COPY_NONTHINKING_TOKENIZER=0." >&2
        exit 1
    elif [ ! -f "${src}" ]; then
        echo "Non-thinking tokenizer_config.json not found at ${src}" >&2
        exit 1
    fi
    echo "== Qwen3-8B-Base: copy non-thinking tokenizer_config.json from ${QWEN3_8B_TOKENIZER_FROM} =="
    cp "${src}" "${QWEN3_8B_HF}/tokenizer_config.json"
fi

convert_one "Qwen3-4B-Instruct-2507"      "qwen3-4B-Instruct-2507.sh"      "${QWEN3_4B_HF}"  "${QWEN3_4B_SAVE}"
convert_one "Qwen3-8B-Base"                "qwen3-8B.sh"                    "${QWEN3_8B_HF}"  "${QWEN3_8B_SAVE}"
convert_one "Qwen3-30B-A3B-Instruct-2507"  "qwen3-30B-A3B-Instruct-2507.sh" "${QWEN3_30B_HF}" "${QWEN3_30B_SAVE}"

echo "== done =="
