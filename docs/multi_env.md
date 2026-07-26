# Multi-environment distillation

ReOPD's offline prefix pool decouples environments from training: math (ReTool)
and search (Search-R1) trajectories are collected separately by their own
teachers, merged into one pool, and a single student is distilled jointly —
without keeping either environment online during student training.

This guide mirrors the [main README](../README.md) (which walks through math) and
the [search guide](search.md), repeating only the **multi-environment** parts.
Sections that are identical (overview, repo layout, base install, citation) are
not duplicated.

## 📦 Installation

You need **both** environments installed, since the pooled data spans both:

- Math (ReTool): covered by the base install — see the [main README](../README.md#-installation).
- Search (Search-R1): extra deps, the retriever conda env, and the ~132 GB index — see the [search guide](search.md#-installation).

## 📚 Datasets

| Stage | Dataset |
| --- | --- |
| Cold start (SFT) | [`baohao/both-cold-start`](https://huggingface.co/datasets/baohao/both-cold-start) |
| Teacher GRPO | Per environment: [`baohao/math-train`](https://huggingface.co/datasets/baohao/math-train), [`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train) |
| ReOPD prefix pools | Per teacher: `Math_<Teacher>_SFT-RL_Prefix`, `Search_<Teacher>_SFT-RL_Prefix` |
| Evaluation | Per environment: math benchmarks, [`baohao/search-test`](https://huggingface.co/datasets/baohao/search-test) |

## ⚡ Training

Same stages as the main README, but the student is cold-started on both
environments and distilled from both teachers at once.

> **You can start from any stage.** The multi-env cold start (`Both_*_SFT`) and the two single-env teachers (`Math_*_SFT-RL`, `Search_*_SFT-RL`) are released — see [Trained Models](#-trained-models). A downloaded checkpoint used as a *student* needs converting to torch_dist for `REF_LOAD` first — see the [Quickstart](../README.md#-quickstart).

### 1. Cold start (SFT)

Download and convert the base model as in the [main README](../README.md#1-cold-start-sft) (step 1a is environment-independent), then run the shared cold-start script with the **multi-env** data:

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

There is **no separate multi-env teacher** — the multi-environment setting reuses
the two single-env teachers. Train them (or download the released `_SFT-RL`
models) with:

- Math teacher: [main README](../README.md#2-teacher-grpo) → `scripts/train/teacher_grpo_math.sh`
- Search teacher: [search guide](search.md#2-teacher-grpo) → `scripts/train/teacher_grpo_search.sh`

Each run writes its own prefix pool to `SAVE_DIR/rollout_debug/`; the two pools are merged for distillation.

### 3. ReOPD (ours)

Build a prefix pool per environment from each teacher's `SAVE_DIR/rollout_debug/`:

```bash
python data/build_prefix_pool_math.py   --rollout-dir /path/to/math_teacher/rollout_debug \
    --prompt-data /path/to/math_rl_data/train.jsonl    --output /path/to/math_prefix_pool.jsonl
python data/build_prefix_pool_search.py --rollout-dir /path/to/search_teacher/rollout_debug \
    --prompt-data /path/to/search_rl_data/train.parquet --output /path/to/search_prefix_pool.parquet
```

Or download the released pools instead of rebuilding them — `Math_<Teacher>_SFT-RL_Prefix` and `Search_<Teacher>_SFT-RL_Prefix` (see the [collection](https://huggingface.co/collections/baohao/reopd)).

**Merge the two pools into one file.** Unlike the stage-4 baseline (which reads
two prompt files through `MixedTaskDataSource`), multi-env ReOPD trains on a
single merged pool — every row already carries `metadata.task`, so the trainer
routes it to the right teacher:

```bash
python train/src/prepare_mixed_data.py \
    --retool-data /path/to/math_prefix_pool.jsonl \
    --search-data /path/to/search_prefix_pool.parquet \
    --output /path/to/both_prefix_pool.jsonl
```

The paper's 4B run merges both released pools in full (≈82k math + ≈145k search
rows); `--max-retool` / `--max-search` cap either side to change the ratio.

**Distill.** Both teachers run as **frozen models inside the actor's SGLang
config** rather than as separate servers — slime places them on the same node
and routes by model name:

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

The script renders the SGLang config from the two teacher paths into `SAVE_DIR`;
pass a ready one with `SGLANG_CONFIG=` (template:
[`../train/configs/sglang_multiteacher.example.yaml`](../train/configs/sglang_multiteacher.example.yaml)).

The student replays prefixes, so it emits **one turn per sample** in both
environments (`TOOL_SANDBOX_MAX_TURNS=1`, `SEARCH_R1_MAX_TURNS=1`). Start the
retrievers yourself before running — the config already claims all 8 GPUs for
the actor and teachers, but the retrievers need only ~5–7 GB per GPU and
co-reside fine.

### 4. OPD (online baseline)

Serve both teachers, then run the multi-teacher trainer. Each sample carries `metadata.task`; the trainer routes it to the matching rollout, reward, and frozen teacher, and attaches teacher logprobs in `sample.teacher_log_probs` for the reverse-KL OPD loss.

OPD trains on the **same two prompt files the teachers were RL'd on** ([`baohao/math-train`](https://huggingface.co/datasets/baohao/math-train) + [`baohao/search-train`](https://huggingface.co/datasets/baohao/search-train)), mixed at rollout time. `opd_both.sh` serves both teachers and runs the training:

```bash
RETOOL_TEACHER_MODEL_PATH=/path/to/Math_..._SFT-RL_hf \
SEARCH_R1_TEACHER_MODEL_PATH=/path/to/Search_..._SFT-RL_hf \
HF_CHECKPOINT=/path/to/both_student_hf \
REF_LOAD=/path/to/both_student_torch_dist \
RETOOL_PROMPT_DATA=/path/to/math_rl_data/train.jsonl \
SEARCH_R1_PROMPT_DATA=/path/to/search_rl_data/train.parquet \
SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/opd_both.sh
```

- **Teachers** are served on GPUs 4,5 (math) and 6,7 (search), TP1 × DP2 each; the student trains across all 8. Skip launching either with `START_RETOOL_TEACHER=0` / `START_SEARCH_R1_TEACHER=0` plus the matching `*_TEACHER_URL`.
- **Retrievers** must be running for the search half — start them as in the [search guide](search.md#2-teacher-grpo) and point `SEARCH_URL` at them.
- `MIXED_TASK_ORDER` sets the within-batch ratio (`retool,search-r1` = 1:1; repeat a task to change it, e.g. `retool,search-r1,search-r1` = 1:2).

See [`../train/README.md`](../train/README.md) for teacher routing and every environment variable.

## 🎓 Evaluation

A multi-env student is evaluated on **both** suites, using the per-environment pipelines unchanged:

```bash
# math benchmarks
bash scripts/eval/math.sh /path/to/model

# search benchmarks
MODEL_PATH=/path/to/model DATA_DIR=/path/to/search_data bash scripts/eval/search.sh
```

See the [main README](../README.md#-evaluation) and [search guide](search.md#-evaluation) for the knobs.

## 🤗 Trained Models

| Role | Naming pattern | Example |
| --- | --- | --- |
| Multi-env cold start | `Both_<Base>_SFT` | [`baohao/Both_Qwen3-4B-Instruct-2507_SFT`](https://huggingface.co/baohao/Both_Qwen3-4B-Instruct-2507_SFT) |
| Multi-env student | `<Method>_Math-Search_<Teacher>_to_Both_<Student>` | [`baohao/OPD_Math-Search_Qwen3-4B-Instruct-2507_SFT-RL_to_Both_Qwen3-4B-Instruct-2507_SFT`](https://huggingface.co/baohao/OPD_Math-Search_Qwen3-4B-Instruct-2507_SFT-RL_to_Both_Qwen3-4B-Instruct-2507_SFT) |

The teachers are the single-env `Math_*_SFT-RL` / `Search_*_SFT-RL` models. All are in the [Hugging Face collection](https://huggingface.co/collections/baohao/reopd); the full naming scheme is in the main README's [Trained Models](../README.md#-trained-models).
