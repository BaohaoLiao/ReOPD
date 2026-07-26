# Search (Search-R1) environment

Search-specific parts only — everything else follows the [main README](../README.md), which walks through math.

## 📦 Installation

After the [base install](../README.md#-installation), add the Search-R1 deps to the **training** env:

```bash
pip install chardet tensordict
git clone https://github.com/PeterGriffinJin/Search-R1.git && cd Search-R1
pip install -e . --no-deps
```

The local dense retriever needs a **separate conda env** to avoid clashing with the training stack:

```bash
conda create -n retriever python=3.10 -y && conda activate retriever
conda install pytorch==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install "transformers==4.46.3" datasets pyserini huggingface_hub uvicorn fastapi
pip install faiss-gpu-cu12          # A100 (SM80)

# must print a non-zero GPU count — the server runs with --faiss_gpu
python -c "import faiss, torch; print(faiss.__version__, faiss.get_num_gpus(), torch.cuda.is_available())"
```

> **H100 (SM90):** prebuilt faiss wheels ship no SM90 kernels. Build faiss v1.9.0 from source with `-DCMAKE_CUDA_ARCHITECTURES="80;90"` ([docs](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)).

### Retriever index and corpus

The server needs `e5_Flat.index` and `wiki-18.jsonl` in `DATA_DIR`. The index ships as split parts and the corpus is gzipped:

```bash
DATA_DIR=/path/to/search_data
python eval/search/local_dense_retriever/download.py --save_path $DATA_DIR
cat $DATA_DIR/part_* > $DATA_DIR/e5_Flat.index
gzip -d $DATA_DIR/wiki-18.jsonl.gz
```

~60–70 GB to download, ~132 GB extracted; the parts can be deleted afterwards. The retriever model (`intfloat/e5-base-v2`, override with `RETRIEVER_PATH`) is pulled on first use. First startup loads the index (a few minutes); afterwards 1–2 minutes and ~5–7 GB per GPU.

## 📚 Datasets

| Stage | Dataset |
| --- | --- |
| 1 Cold start | [`baohao/search-cold-start`](https://huggingface.co/datasets/baohao/search-cold-start) |
| 2 Teacher GRPO | [`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train) |
| 3 ReOPD pool | [`Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix) (144,504 rows), [`Search_Qwen3-8B_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-8B_SFT-RL_Prefix) (141,365) |
| Evaluation | [`baohao/search-test`](https://huggingface.co/datasets/baohao/search-test) (automatic) |

## ⚡ Training

Same four stages as the [main README](../README.md#-training). The paper's search models are dense — `qwen3-4b` and `qwen3-8b`, no MoE teacher.

> **Start from any stage.** `Search_*_SFT` and `Search_*_SFT-RL` are released. A checkpoint used as a *student* needs a torch_dist conversion for `REF_LOAD` first — see the [Quickstart](../README.md#-quickstart).

### 1. Cold start (SFT)

Base-model download and conversion are environment-independent ([step 1a](../README.md#1-cold-start-sft)). Then:

```bash
hf download baohao/search-cold-start --repo-type dataset --local-dir /path/to/data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/Qwen3-4B-Instruct-2507 \
REF_LOAD=/path/to/Qwen3-4B-Instruct-2507/torch_dist \
PROMPT_DATA=/path/to/data/train.parquet \
SAVE_DIR=/path/to/output \
    bash scripts/train/cold_start.sh
```

### 2. Teacher GRPO

Re-materialize the cold-start checkpoint (torch_dist → HF → torch_dist) exactly as in the [main README](../README.md#2-teacher-grpo). One command then starts the retrievers, runs GRPO with truncated importance sampling (TIS), and tears the retrievers down:

```bash
hf download baohao/search-train --repo-type dataset --local-dir /path/to/rl_data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/sft_hf \
REF_LOAD=/path/to/sft_torch_dist \
PROMPT_DATA=/path/to/rl_data/train.parquet \
DATA_DIR=/path/to/search_data \
SAVE_DIR=/path/to/teacher_run \
    bash scripts/train/teacher_grpo_search.sh
```

| `MODEL` | Config | TP | GPUs/engine | SGLang mem |
| --- | --- | --- | --- | --- |
| `qwen3-4b` (default) | qwen3-4B-Instruct-2507.sh | 2 | 2 | 0.6 |
| `qwen3-8b` | qwen3-8B.sh (Qwen3-8B-Base) | 4 | 4 | 0.5 |

Rollouts land in `SAVE_DIR/rollout_debug/` — the prefix pool for stage 3. `USE_TIS=0` disables TIS; `START_RETRIEVER=0 SEARCH_URL=...` reuses running retrievers.

> **GPUs:** retrievers and training share all 8. The two retrieval servers span GPUs 0–3 and 4–7 (~5–7 GB each) while training and rollout also use all 8 — hence the low SGLang memory fraction (0.5–0.6). Adjust `RETRIEVER_GPU_GROUPS` / `RETRIEVER_PORTS` for a different node size.

### 3. ReOPD (ours)

**a. Build the pool** (`ω(t; κ) = κ^t`, κ = 0.6):

```bash
python data/build_prefix_pool_search.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.parquet \
    --output /path/to/search_prefix_pool.parquet
```

The validator is Search-R1-specific: inline `<tool_call>` JSON with a non-empty `search` query, every call answered by a `tool` message, leaked `<|im_end|>` stripped, non-empty final `\boxed{}`. Flags: [`../data/README.md`](../data/README.md). Or download a released pool (table above).

**b. Distill:**

```bash
TEACHER=qwen3-4b STUDENT=qwen3-4b \
TEACHER_MODEL_PATH=/path/to/teacher_sft_rl_hf \
HF_CHECKPOINT=/path/to/student_sft_hf \
REF_LOAD=/path/to/student_sft_torch_dist \
PROMPT_DATA=/path/to/search_prefix_pool.parquet \
DATA_DIR=/path/to/search_data \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/reopd_search.sh
```

The paper's pairs — switching pair is just `TEACHER` plus the matching checkpoint and pool:

| Pair | `TEACHER` | `STUDENT` | Pool |
| --- | --- | --- | --- |
| 4B → 4B | `qwen3-4b` | `qwen3-4b` | `Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` |
| 8B → 4B | `qwen3-8b` | `qwen3-4b` | `Search_Qwen3-8B_SFT-RL_Prefix` |

Both teachers are served TP1 × DP4 on `TEACHER_GPUS` (default 4–7); the student trains on `STUDENT_GPUS` (0–3). Versus the stage-4 baseline:

| | ReOPD (3) | OPD (4) |
| --- | --- | --- |
| Student turns / sample | **1** (`SEARCH_R1_MAX_TURNS=1`) | 4 |
| Search traffic | at most one call per sample | a full episode per sample |

Retrievers are still started (that single turn may issue a search call); `START_RETRIEVER=0 SEARCH_URL=...` reuses running ones.

### 4. OPD (online baseline)

Same command with `opd_search.sh` and the **RL prompts** ([`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train)) instead of the pool — the student rolls out live, issuing real search calls:

```bash
TEACHER=qwen3-4b STUDENT=qwen3-4b \
TEACHER_MODEL_PATH=/path/to/teacher_sft_rl_hf \
HF_CHECKPOINT=/path/to/student_sft_hf \
REF_LOAD=/path/to/student_sft_torch_dist \
PROMPT_DATA=/path/to/rl_data/train.parquet \
DATA_DIR=/path/to/search_data \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/opd_search.sh
```

`START_SEARCH_R1_TEACHER=0 SEARCH_R1_TEACHER_URL=...` uses an external teacher. Every variable: [`../train/README.md`](../train/README.md).

## 🎓 Evaluation

```bash
# HF checkpoint:
MODEL_PATH=/path/to/hf_model DATA_DIR=/path/to/search_data \
    bash scripts/eval/search.sh

# torch_dist checkpoints from a run:
RUN_DIR=/path/to/run ORIGIN_HF_DIR=/path/to/base_hf \
    DATA_DIR=/path/to/search_data \
    bash scripts/eval/search.sh iter_0000199 iter_0000219
```

One pipeline: start retrievers → serve → evaluate on NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, Musique, Bamboogle → tear down. Override the test set with `DATASET=`, the retriever env with `RETRIEVER_CONDA_ENV`, and skip startup with `START_RETRIEVER=0` / `START_SGLANG=0`.

> **GPUs:** eval defaults to `MEM_FRACTION_STATIC=0.85`, nearly all GPU memory. On a 16-GPU node give SGLang its own half (`SGLANG_CUDA_VISIBLE_DEVICES=8,...,15`) with retrievers on 0–7; to co-reside on one 8-GPU node, lower it (e.g. `0.6`) so the retrievers keep their ~5–7 GB per GPU.

## 🤗 Trained Models

Same naming scheme as the [main README](../README.md#-trained-models) with the `Search` prefix: `Search_<Base>_SFT`, `Search_<Base>_SFT-RL`, `ReOPD_Search_<teacher>_to_Search_<student>`, `OPD_Search_<teacher>_to_Search_<student>`. All in the [collection](https://huggingface.co/collections/baohao/reopd).

```bash
hf download baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL --local-dir /path/to/model
MODEL_PATH=/path/to/model DATA_DIR=/path/to/search_data bash scripts/eval/search.sh
```
