# Search (Search-R1) environment

End-to-end guide for the Search-R1 retrieval-QA environment. It mirrors the
[main README](../README.md), which walks through the math environment — only the
**search-specific** parts are repeated here. Sections that are identical
(overview, repo layout, base install, citation) are not duplicated; follow the
main README for those.

## 📦 Installation

Set up the base slime environment first ([main README](../README.md#-installation)), then add the search extras.

Install the [Search-R1](https://github.com/PeterGriffinJin/Search-R1) dependencies in the training environment:

```bash
pip install chardet tensordict
git clone https://github.com/PeterGriffinJin/Search-R1.git && cd Search-R1
pip install -e . --no-deps
```

The local dense retriever needs a **separate conda environment** to avoid conflicts with the training stack:

```bash
conda create -n retriever python=3.10 -y
conda activate retriever
conda install pytorch==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install "transformers==4.46.3" datasets pyserini huggingface_hub uvicorn fastapi

# faiss with GPU support — required by retrieval_server.py (pick one):
pip install faiss-gpu-cu12                              # A100 (SM80): PyPI wheel works
# conda install faiss-gpu=1.8.0 -c pytorch -c nvidia -y  # alternative via conda
```

> **H100 (SM90) note:** the prebuilt faiss wheels do not ship SM90 kernels — build faiss v1.9.0 from source with `-DCMAKE_CUDA_ARCHITECTURES="80;90"` (see [faiss install docs](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)).

Verify the environment before going further:

```bash
python -c "import faiss, torch; print(faiss.__version__, faiss.get_num_gpus(), torch.cuda.is_available())"
```

`get_num_gpus()` must be > 0 — the retrieval server is started with `--faiss_gpu`.

### Retriever index and corpus

The retrieval server needs two files in `DATA_DIR`: the e5 FAISS index (`e5_Flat.index`) and the 2018 Wikipedia corpus (`wiki-18.jsonl`). Download them from the Search-R1 hubs, then reassemble — the index ships as split parts and the corpus is gzipped:

```bash
DATA_DIR=/path/to/search_data

# Downloads part_aa + part_ab (index) and wiki-18.jsonl.gz (corpus)
python eval/search/local_dense_retriever/download.py --save_path $DATA_DIR

# Concatenate the split index parts
cat $DATA_DIR/part_* > $DATA_DIR/e5_Flat.index

# Decompress the corpus
gzip -d $DATA_DIR/wiki-18.jsonl.gz
```

> **Disk space:** roughly **60–70 GB** to download and **~132 GB** after extraction. The parts can be deleted after concatenation.

The retriever model (`intfloat/e5-base-v2`, the `RETRIEVER_PATH` default) is pulled from the hub on first use; pass a local dir instead if you run offline. First startup downloads the model and loads the index (a few minutes); afterwards startup is 1–2 minutes and each GPU uses ~5–7 GB.

## 📚 Datasets

| Stage | Dataset |
| --- | --- |
| Cold start (SFT) | [`baohao/search-cold-start`](https://huggingface.co/datasets/baohao/search-cold-start) |
| Teacher GRPO | [`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train) |
| ReOPD prefix pool | [`baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix), [`baohao/Search_Qwen3-8B_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-8B_SFT-RL_Prefix) |
| Evaluation | [`baohao/search-test`](https://huggingface.co/datasets/baohao/search-test) (downloaded automatically) |

## ⚡ Training

Same protocol as the main README: cold start → teacher GRPO → ReOPD (ours) → OPD (baseline).

> **You can start from any stage.** The `Search_*_SFT` (cold start) and `Search_*_SFT-RL` (teacher) checkpoints are released — see [Trained Models](#-trained-models). A downloaded checkpoint used as a *student* needs converting to torch_dist for `REF_LOAD` first — see the [Quickstart](../README.md#-quickstart).

### 1. Cold start (SFT)

Download and convert the base model exactly as in the [main README](../README.md#1-cold-start-sft) (step 1a is environment-independent), then run the shared cold-start script with the **search** data:

```bash
hf download baohao/search-cold-start --repo-type dataset --local-dir /path/to/data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/Qwen3-4B-Instruct-2507 \
REF_LOAD=/path/to/Qwen3-4B-Instruct-2507/torch_dist \
PROMPT_DATA=/path/to/data/train.parquet \
SAVE_DIR=/path/to/output \
    bash scripts/train/cold_start.sh
```

`MODEL` presets (config, parallelism, optimizer offload) are the same as in the main README. The paper's search models are the dense `qwen3-4b` and `qwen3-8b`.

### 2. Teacher GRPO

First re-materialize the cold-start checkpoint into a clean HF + torch_dist pair, exactly as in the [main README](../README.md#2-teacher-grpo) (torch_dist → HF → torch_dist).

Search rollouts query a live retriever. Like the eval pipeline, one command starts the retrieval servers, runs GRPO (with truncated importance sampling, TIS), and shuts the retrievers down at the end:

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

`MODEL` selects the config, parallelism, and RL rollout-engine / memory settings — the paper's search teachers are the dense models (no MoE teacher for search):

| `MODEL` | Config | TP | GPUs/engine | SGLang mem |
| --- | --- | --- | --- | --- |
| `qwen3-4b` (default) | qwen3-4B-Instruct-2507.sh | 2 | 2 | 0.6 |
| `qwen3-8b` | qwen3-8B.sh (Qwen3-8B-Base) | 4 | 4 | 0.5 |

On-policy rollouts are written to `SAVE_DIR/rollout_debug/` — the replayed-prefix pool for student distillation. Disable TIS with `USE_TIS=0`. Reuse already-running retrievers with `START_RETRIEVER=0 SEARCH_URL=...`.

> **GPUs:** retrievers and training share the same 8 GPUs. The two retrieval servers span GPUs 0–3 and 4–7 (~5–7 GB each) while training and rollout also use all 8 — the SGLang memory fraction (0.5–0.6) is set low enough to leave the retrievers their room. Adjust `RETRIEVER_GPU_GROUPS` / `RETRIEVER_PORTS` for a different node size.

### 3. ReOPD (ours)

ReOPD replays prefixes from the teacher's stage-2 rollouts instead of rolling the student out live: the student produces a **single turn** per sample (`SEARCH_R1_MAX_TURNS=1`) rather than driving a full multi-turn search episode.

**Step 3a — build the prefix pool.** Filter the teacher's rollouts and fan them into per-turn rows with the step-decay schedule (`ω(t; κ) = κ^t`, κ = 0.6):

```bash
python data/build_prefix_pool_search.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.parquet \
    --output /path/to/search_prefix_pool.parquet
```

The validator is Search-R1-specific: inline `<tool_call>` JSON with a non-empty `search` query, every call answered by a `tool` message, leaked `<|im_end|>` markers stripped, and a non-empty final `\boxed{}`. See [`../data/README.md`](../data/README.md) for all flags.

> **Or skip the build.** The search prefix pools are released — pick the one matching your teacher:
>
> | Teacher | Prefix pool | Rows |
> | --- | --- | --- |
> | Qwen3-4B-Instruct-2507 | [`baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix) | 144,504 |
> | Qwen3-8B | [`baohao/Search_Qwen3-8B_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-8B_SFT-RL_Prefix) | 141,365 |
>
> ```bash
> hf download baohao/Search_Qwen3-8B_SFT-RL_Prefix --repo-type dataset --local-dir /path/to/pool
> ```

**Step 3b — distill.**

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

The paper's search pairs — switching pair is just `TEACHER` plus the matching checkpoint and pool:

| Pair | `TEACHER` | `STUDENT` | Prefix pool |
| --- | --- | --- | --- |
| 4B → 4B | `qwen3-4b` | `qwen3-4b` | `Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` |
| 8B → 4B | `qwen3-8b` | `qwen3-4b` | `Search_Qwen3-8B_SFT-RL_Prefix` |

Both teachers are served TP1 × DP4 on `TEACHER_GPUS` (default 4–7); the student trains on `STUDENT_GPUS` (default 0–3). Every other hyperparameter is shared.

What differs from the stage-4 baseline, beyond the prefix data:

| | ReOPD (stage 3) | OPD (stage 4) |
| --- | --- | --- |
| Student turns per sample | **1** (`SEARCH_R1_MAX_TURNS=1`) | 4 |
| Search traffic during training | at most one call per sample | a full episode per sample |

The retrievers are still started (that single turn may issue a search call); reuse running ones with `START_RETRIEVER=0 SEARCH_URL=...`.

### 4. OPD (online baseline)

One command starts the retrieval servers, serves the stage-2 teacher, trains the student against it with the OPD reverse-KL loss, and shuts everything down at the end. OPD uses the **same prompts as teacher GRPO** ([`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train)) — the student rolls out on them live, issuing real search calls:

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

- **Teacher** = the `_SFT-RL` checkpoint from stage 2, served on `TEACHER_GPUS` (default 4–7) with TP1 × DP4.
- **Student** = the `_SFT` cold-start checkpoint from stage 1, trained on `STUDENT_GPUS` (default 0–3). `STUDENT=qwen3-8b` switches to `qwen3-8B.sh` and turns optimizer offload on.
- Reuse already-running retrievers with `START_RETRIEVER=0 SEARCH_URL=...`, or an external teacher with `START_SEARCH_R1_TEACHER=0 SEARCH_R1_TEACHER_URL=...`.

See [`../train/README.md`](../train/README.md) for teacher routing and every environment variable.

## 🎓 Evaluation

One pipeline starts the retrieval servers, serves the model, and evaluates on `baohao/search-test`:

```bash
# Ready HF checkpoint:
MODEL_PATH=/path/to/hf_model DATA_DIR=/path/to/search_data \
    bash scripts/eval/search.sh

# Megatron torch_dist checkpoints from a training run:
RUN_DIR=/path/to/run ORIGIN_HF_DIR=/path/to/base_hf \
    DATA_DIR=/path/to/search_data \
    bash scripts/eval/search.sh iter_0000199 iter_0000219
```

Benchmarks: NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, Musique, Bamboogle. The test set defaults to [`baohao/search-test`](https://huggingface.co/datasets/baohao/search-test); override with `DATASET=`. The retriever runs in its own conda env (`RETRIEVER_CONDA_ENV`, default `retriever`). Reuse already-running servers with `START_RETRIEVER=0` / `START_SGLANG=0`. Key settings are grouped at the top of the script.

> **GPUs:** unlike training, the eval server defaults to `MEM_FRACTION_STATIC=0.85`, which claims nearly all GPU memory. On a 16-GPU node give SGLang its own half (`SGLANG_CUDA_VISIBLE_DEVICES=8,...,15`) while the retrievers stay on 0–7. To co-reside on a single 8-GPU node instead, lower it (e.g. `MEM_FRACTION_STATIC=0.6`) so the retrievers keep their ~5–7 GB per GPU.

## 🤗 Trained Models

Search checkpoints follow the same naming scheme as the main README's [Trained Models](../README.md#-trained-models), with the `Search` environment prefix:

| Role | Example |
| --- | --- |
| Cold start (SFT) | `baohao/Search_Qwen3-4B-Instruct-2507_SFT` |
| Teacher (SFT-RL) | `baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL` |
| OPD student | `baohao/OPD_Search_<teacher>_to_Search_<student>` |
| **ReOPD student (ours)** | `baohao/ReOPD_Search_<teacher>_to_Search_<student>` |

All are in the [Hugging Face collection](https://huggingface.co/collections/baohao/reopd). To reproduce, download one and point the eval pipeline at it:

```bash
hf download baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL --local-dir /path/to/model
MODEL_PATH=/path/to/model DATA_DIR=/path/to/search_data bash scripts/eval/search.sh
```
