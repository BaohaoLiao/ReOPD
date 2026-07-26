# Multi-environment distillation

One student distilled from both teachers at once. The offline pool decouples environments from training: math (ReTool) and search (Search-R1) trajectories are collected separately by their own teachers, merged into one pool, and replayed jointly.

Multi-environment parts only — everything else follows the [main README](../README.md) and the [search guide](search.md).

## 📦 Installation

Both environments, since the pooled data spans both: math is covered by the [base install](../README.md#-installation); search needs extra deps, the retriever conda env, and the ~132 GB index ([search guide](search.md#-installation)).

## 📚 Datasets

| Stage | Dataset |
| --- | --- |
| 1 Cold start | [`baohao/both-cold-start`](https://huggingface.co/datasets/baohao/both-cold-start) |
| 2 Teacher GRPO | Per environment: [`math-train`](https://huggingface.co/datasets/baohao/math-train), [`search-train`](https://huggingface.co/datasets/baohao/search-train) |
| 3 ReOPD pools | Per teacher: `Math_<Teacher>_SFT-RL_Prefix`, `Search_<Teacher>_SFT-RL_Prefix` |

## ⚡ Training

> **Start from any stage.** `Both_*_SFT` and the two single-env teachers are released. A checkpoint used as a *student* needs a torch_dist conversion for `REF_LOAD` first — see the [Quickstart](../README.md#-quickstart).

### 1. Cold start (SFT)

Base-model download and conversion as in the [main README](../README.md#1-cold-start-sft), then SFT on the multi-env data:

```bash
hf download baohao/both-cold-start --repo-type dataset --local-dir /path/to/data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/Qwen3-4B-Instruct-2507 \
REF_LOAD=/path/to/Qwen3-4B-Instruct-2507/torch_dist \
PROMPT_DATA=/path/to/data/train.parquet \
SAVE_DIR=/path/to/output \
    bash scripts/train/cold_start.sh
```

### 2. Teacher GRPO

**No separate multi-env teacher** — this setting reuses the two single-env teachers. Train them (or download the released `_SFT-RL` models) with [`teacher_grpo_math.sh`](../README.md#2-teacher-grpo) and [`teacher_grpo_search.sh`](search.md#2-teacher-grpo). Each run writes its own pool to `SAVE_DIR/rollout_debug/`.

### 3. ReOPD (ours)

**a. Build one pool per environment**, then merge them — multi-env ReOPD reads a *single* file, and every row already carries `metadata.task` for routing:

```bash
python data/build_prefix_pool_math.py   --rollout-dir /path/to/math_teacher/rollout_debug \
    --prompt-data /path/to/math_rl_data/train.jsonl    --output /path/to/math_prefix_pool.jsonl
python data/build_prefix_pool_search.py --rollout-dir /path/to/search_teacher/rollout_debug \
    --prompt-data /path/to/search_rl_data/train.parquet --output /path/to/search_prefix_pool.parquet

python train/src/prepare_mixed_data.py \
    --retool-data /path/to/math_prefix_pool.jsonl \
    --search-data /path/to/search_prefix_pool.parquet \
    --output /path/to/both_prefix_pool.jsonl
```

The paper's 4B run merges both released pools in full (≈82k math + ≈145k search rows); `--max-retool` / `--max-search` change the ratio.

**b. Distill.** Both teachers run as **frozen models inside the actor's SGLang config**, not as separate servers — slime places them on the same node and routes by model name:

| Model | GPUs | `update_weights` |
| --- | --- | --- |
| `actor` (student) | 4 | true |
| `retool_teacher` | 2 | false |
| `search_r1_teacher` | 2 | false |

```bash
RETOOL_TEACHER_MODEL_PATH=/path/to/Math_..._SFT-RL/hf \
SEARCH_R1_TEACHER_MODEL_PATH=/path/to/Search_..._SFT-RL/hf \
HF_CHECKPOINT=/path/to/both_student_hf \
REF_LOAD=/path/to/both_student_torch_dist \
PROMPT_DATA=/path/to/both_prefix_pool.jsonl \
SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/reopd_both.sh
```

The script renders that config into `SAVE_DIR` from the two teacher paths; pass a ready one with `SGLANG_CONFIG=` ([template](../train/configs/sglang_multiteacher.example.yaml)). The student emits **one turn per sample** in both environments. Start the retrievers yourself first — the config claims all 8 GPUs, but retrievers need only ~5–7 GB each and co-reside fine.

### 4. OPD (online baseline)

Trains on the **same two prompt files the teachers were RL'd on**, mixed at rollout time. `opd_both.sh` serves both teachers itself (math on GPUs 4,5; search on 6,7, TP1 × DP2 each) while the student trains across all 8:

```bash
RETOOL_TEACHER_MODEL_PATH=/path/to/Math_..._SFT-RL/hf \
SEARCH_R1_TEACHER_MODEL_PATH=/path/to/Search_..._SFT-RL/hf \
HF_CHECKPOINT=/path/to/both_student_hf \
REF_LOAD=/path/to/both_student_torch_dist \
RETOOL_PROMPT_DATA=/path/to/math_rl_data/train.jsonl \
SEARCH_R1_PROMPT_DATA=/path/to/search_rl_data/train.parquet \
SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/opd_both.sh
```

`MIXED_TASK_ORDER` sets the within-batch ratio (`retool,search-r1` = 1:1; repeat a task for 1:2). Skip either teacher with `START_RETOOL_TEACHER=0` / `START_SEARCH_R1_TEACHER=0` plus the matching `*_TEACHER_URL`. Retrievers must be running for the search half. Every variable: [`../train/README.md`](../train/README.md).

## 🎓 Evaluation

Both suites, per-environment pipelines unchanged:

```bash
bash scripts/eval/math.sh /path/to/model
MODEL_PATH=/path/to/model DATA_DIR=/path/to/search_data bash scripts/eval/search.sh
```

Knobs: [main README](../README.md#-evaluation) and [search guide](search.md#-evaluation).

## 🤗 Trained Models

`Both_<Base>_SFT` for the multi-env cold start, `<Method>_Math-Search_<Teacher>_to_Both_<Student>` for the students. Teachers are the single-env `Math_*_SFT-RL` / `Search_*_SFT-RL` models. All in the [collection](https://huggingface.co/collections/baohao/reopd); full scheme in the [main README](../README.md#-trained-models).
