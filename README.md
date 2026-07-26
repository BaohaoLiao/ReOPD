<div align="center">

## Multi-Turn On-Policy Distillation with Prefix Replay

ReOPD distills a teacher agent into a student **without any environment interaction during student training**: the student acts on prefixes replayed from pre-collected teacher trajectories, while the teacher provides dense per-step supervision. It matches or improves online OPD accuracy with **zero tool calls** and **≥4× faster rollouts** during training.

<p align="center">
  <a href="https://arxiv.org/abs/2607.04763"><img src="https://img.shields.io/badge/arXiv-2607.04763-b31b1b?style=flat&labelColor=555" alt="arXiv"></a>
  <a href="https://baohaoliao.github.io/ReOPD/"><img src="https://img.shields.io/badge/🌐 Project-Page-blue?style=flat&labelColor=555" alt="Project Page"></a>
  <a href="https://github.com/BaohaoLiao/ReOPD"><img src="https://img.shields.io/badge/github-ReOPD-181717?style=flat&labelColor=555&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://huggingface.co/collections/baohao/reopd"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-blue" alt="Hugging Face collection"></a>
</p>

</div>

## 🔥 News

- **[07/2026]** ReOPD reproduction code is released!

## 🌟 Overview

<div align="center">
<img alt="OPD vs ReOPD" src="assets/reopd_overview.png" width="800">
</div>

Fully online on-policy distillation (OPD, top) is costly for agentic tasks: every update re-rolls the student through a live environment and queries the teacher at each visited history. ReOPD (bottom) replays a **teacher-forced prefix** from an offline trajectory pool — collected for free during the teacher's RL training — and lets the student act only at the supervised step. Because multi-turn OPD suffers a **two-sided distribution shift** (student occupancy vs. teacher reliability), ReOPD applies a **step-decaying schedule** that emphasizes early, low-shift prefixes: positions are sampled with probability `p_t ∝ κ^t` (κ = 0.6) at data-processing time, so the training loss itself stays unchanged.

<div align="center">
<img alt="Accuracy, rollout time, and tool calls" src="assets/accuracy_time_toolcall.png" width="800">
</div>

ReOPD keeps the accuracy benefits of OPD while removing environment interaction: it matches or improves OPD accuracy, trains 4–9× faster per rollout step, and uses zero tool calls during student training (student/teacher: Qwen3-4B-Instruct-2507 / Qwen3-8B).

<div align="center">
<img alt="Multi-environment distillation" src="assets/multi_env.png" width="800">
</div>

The offline pool also decouples environments from training: trajectories from heterogeneous environments (math + Python, search/QA, ...) are collected separately by domain-specific teachers and merged into one pool, so a single student can be distilled jointly without keeping all environments online.

## 📂 Repository Layout

```text
ReOPD/
  data/          # Data preparation: prefix-pool construction, prompt mixing
  train/         # Training: multi-teacher OPD/ReOPD on math (ReTool) + search (Search-R1)
  eval/
    math/        # Python-tool math eval (AIME24/25, AMC23, Minerva, Olympiad, MATH500)
    search/      # Retrieval QA eval (NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, Musique, Bamboogle)
  scripts/
    models/      # Megatron model-arg configs for the paper's base models
    train/       # Training run scripts (convert, cold start, GRPO, distillation)
    eval/        # Eval pipelines: math.sh, search.sh (convert + serve + evaluate)
  tools/         # HF <-> Megatron torch_dist checkpoint converters
  docs/          # Per-environment guides: search.md, multi_env.md
  third_party/
    slime        # Training framework (submodule)
```

This README walks through the **math** environment. Search and multi-environment guides live in [`docs/`](docs/).

## 📦 Installation

Our code is based on our [slime fork](https://github.com/BaohaoLiao/slime) (included as a submodule). Install the base training environment first, then the task-specific extras for the environment(s) you want to run.

### 1. Base environment (slime)

Set up the slime environment following slime's official [quick-start guide](https://github.com/THUDM/slime/blob/main/docs/en/get_started/quick_start.md) (PyTorch with CUDA, Ray, SGLang, Megatron-LM, and the recommended Docker image).

> **Note:** slime's default images target H100/H800 (SM90). For **A100** GPUs, follow [THUDM/slime#1832](https://github.com/THUDM/slime/pull/1832), which adds an A100 patch set (`v0.5.9.a100`), an offline-friendly conda build (`build_conda.a100.sh`), and `docker/Dockerfile.a100`.

Then install ReOPD on top, replacing the slime checkout with our fork:

```bash
git clone https://github.com/BaohaoLiao/ReOPD.git
cd ReOPD
git submodule update --init --recursive
pip install -r requirements.txt
pip install -e third_party/slime --no-deps
```

All training scripts put Megatron-LM on `PYTHONPATH` from `MEGATRON_ROOT`, which defaults to `/root/Megatron-LM` (its location in the slime image). If yours lives elsewhere, export it once:

```bash
export MEGATRON_ROOT=/path/to/Megatron-LM
```

### 2. Math with Python (ReTool) task

The Python tool sandbox runs inside the training environment; its dependencies (`jupyter_client`, `ipykernel`, `psutil`, `sympy`, ...) are already covered by `requirements.txt`. No extra installation is needed.

### 3. Search (Search-R1) task

The search environment needs the Search-R1 dependencies and a separate conda env for the local dense retriever — see the [search guide](docs/search.md#-installation).

## 🚀 Quickstart

Two shortest paths to a result. Both assume the [installation](#-installation) above.

**A. Reproduce a reported number** (eval only, no training):

```bash
hf download baohao/ReOPD_Math_Qwen3-8B_SFT-RL_to_Math_Qwen3-4B-Instruct-2507_SFT \
    --local-dir /path/to/model
DP_SIZE=8 bash scripts/eval/math.sh /path/to/model
```

**B. Reproduce one ReOPD run** from released artifacts — skips cold start (stage 1),
teacher GRPO (stage 2) and pool construction (stage 3a), so only the distillation
itself runs:

```bash
# student = released cold start, teacher = released GRPO teacher, data = released pool
hf download baohao/Math_Qwen3-4B-Instruct-2507_SFT --local-dir /ckpt/student_hf
hf download baohao/Math_Qwen3-8B_SFT-RL           --local-dir /ckpt/teacher_hf
hf download baohao/Math_Qwen3-8B_SFT-RL_Prefix --repo-type dataset --local-dir /data/pool

# slime trains from torch_dist, so convert the student once (the teacher is served
# by SGLang and stays in HF format)
HF_CHECKPOINT=/ckpt/student_hf SAVE=/ckpt/student_torch_dist \
    bash scripts/train/convert_hf_to_torch_dist.sh

TEACHER=qwen3-8b STUDENT=qwen3-4b \
TEACHER_MODEL_PATH=/ckpt/teacher_hf \
HF_CHECKPOINT=/ckpt/student_hf \
REF_LOAD=/ckpt/student_torch_dist \
PROMPT_DATA=/data/pool/train.jsonl \
SAVE_DIR=/runs/reopd_8b_to_4b \
    bash scripts/train/reopd_math.sh
```

Needs 8 GPUs (teacher on 4–7, student on 0–3). Then evaluate the result:

```bash
RUN_DIR=/runs/reopd_8b_to_4b ORIGIN_HF_DIR=/ckpt/student_hf \
    bash scripts/eval/math.sh iter_0000199
```

> **Any released checkpoint needs this conversion once.** The Hub models are HF
> format; every training script also wants a torch_dist `REF_LOAD`. Use
> `scripts/train/convert_hf_to_torch_dist.sh` (with `MODEL_CONFIG=` pointing at the
> matching file in `scripts/models/` for 8B or 30B).

## ⚡ Training

> This section walks through the **math (ReTool)** environment end to end. For **search**, see [`docs/search.md`](docs/search.md); for **multi-environment** joint distillation, see [`docs/multi_env.md`](docs/multi_env.md). The cold-start and distillation scripts are shared across environments — only the data and (for search) the retriever differ.

ReOPD follows this protocol per environment:

1. **Cold start (SFT)** — teach the base model tool use and output format.
2. **Teacher GRPO** — train the teacher with RL; its on-policy rollouts are saved and become the replayed-prefix pool for free.
3. **ReOPD (ours)** — fan the pooled trajectories into per-turn prefix data with the step-decay sampling schedule (`data/`), then train the student with the teacher's per-token logprobs as target — no environment interaction, no tool calls.
4. **OPD (baseline)** — the fully online comparison: the student rolls out live in the environment and queries the teacher at every visited step.

> **You can start from any stage.** Every intermediate checkpoint is released in [Trained Models](#-trained-models) — `_SFT` for cold start, `_SFT-RL` for the teachers. Download the one you need and jump straight to the next stage; convert it to torch_dist first if it is used as a student (`REF_LOAD`), as shown in the [Quickstart](#-quickstart).

### 1. Cold start (SFT)

SFT the base model on tool-use traces so it learns the tool-call format.

**Step 1a — download the base model and convert it to Megatron torch_dist.** The paper uses Qwen3-4B-Instruct-2507 and Qwen3-8B-Base as students and Qwen3-30B-A3B-Instruct-2507 as the teacher:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir /path/to/Qwen3-4B-Instruct-2507
# and/or:  Qwen/Qwen3-8B-Base ,  Qwen/Qwen3-30B-A3B-Instruct-2507
```

slime trains from the torch_dist format, so convert the HF checkpoint once up front (this is what `REF_LOAD` points at below). `convert_all_to_torch_dist.sh` converts any of the paper's base models — set the ones you want (each is written to `<hf_dir>/torch_dist`). For the default Qwen3-4B-Instruct-2507 student:

```bash
QWEN3_4B_HF=/path/to/Qwen3-4B-Instruct-2507 \
    bash scripts/train/convert_all_to_torch_dist.sh
```

To also convert the Qwen3-8B-Base student and the Qwen3-30B-A3B-Instruct-2507 teacher, add their paths:

```bash
QWEN3_4B_HF=/path/to/Qwen3-4B-Instruct-2507 \
QWEN3_8B_HF=/path/to/Qwen3-8B-Base \
QWEN3_30B_HF=/path/to/Qwen3-30B-A3B-Instruct-2507 \
    bash scripts/train/convert_all_to_torch_dist.sh
```

> **Note on Qwen3-8B-Base (non-thinking mode).** The 8B student is SFT'd from Qwen3-8B-Base, which ships without a chat template. To keep it in the same non-thinking format as the Instruct-2507 models, we give it the `tokenizer_config.json` (chat template) from Qwen3-4B-Instruct-2507 before training. The script above does this automatically whenever both `QWEN3_8B_HF` and `QWEN3_4B_HF` are set (disable with `COPY_NONTHINKING_TOKENIZER=0`). If you ever convert Qwen3-8B-Base without `QWEN3_4B_HF`, copy it manually first: `cp /path/to/Qwen3-4B-Instruct-2507/tokenizer_config.json /path/to/Qwen3-8B-Base/`.

To convert a single checkpoint directly (e.g. an SFT/RL output), use `scripts/train/convert_hf_to_torch_dist.sh` with `HF_CHECKPOINT` / `SAVE` — see its header.

**Step 1b — run SFT** on the math cold-start data ([`baohao/math-cold-start`](https://huggingface.co/datasets/baohao/math-cold-start); the same script trains search/multi-env with their datasets — see [`docs/search.md`](docs/search.md) / [`docs/multi_env.md`](docs/multi_env.md)):

```bash
hf download baohao/math-cold-start --repo-type dataset --local-dir /path/to/data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/Qwen3-4B-Instruct-2507 \
REF_LOAD=/path/to/Qwen3-4B-Instruct-2507/torch_dist \
PROMPT_DATA=/path/to/data/train.parquet \
SAVE_DIR=/path/to/output \
    bash scripts/train/cold_start.sh
```

`MODEL` selects the base model and sets the matching config, parallelism, and optimizer offload automatically:

| `MODEL` | Config | TP | EP | Optimizer offload |
| --- | --- | --- | --- | --- |
| `qwen3-4b` (default) | qwen3-4B-Instruct-2507.sh | 2 | 1 | off |
| `qwen3-8b` | qwen3-8B.sh (Qwen3-8B-Base) | 2 | 1 | off |
| `qwen3-30b` | qwen3-30B-A3B-Instruct-2507.sh | 4 | 8 | on |

So the 30B-A3B teacher is just `MODEL=qwen3-30b` with its `HF_CHECKPOINT`/`REF_LOAD`. Any preset value can still be overridden (e.g. `TP_SIZE=4`); all key settings are grouped at the top of the script.

### 2. Teacher GRPO

Train the teacher with GRPO, initialized from the stage-1 cold-start model. slime saves the cold-start checkpoint as a training checkpoint (dist-optimizer state, optimizer moments, ...), so before RL we re-materialize clean weights with a round-trip: **torch_dist → HF → torch_dist**. This yields the two inputs GRPO needs — an HF checkpoint (`--hf-checkpoint`) and a fresh reference load (`--ref-load`).

```bash
# Cold start saves at each epoch boundary and at the end; pick the last one:
COLD_START_RUN=/path/to/output          # the SAVE_DIR you used in step 1b
ITER=$(cat $COLD_START_RUN/latest_checkpointed_iteration.txt)
CKPT=$COLD_START_RUN/iter_$(printf '%07d' $ITER)

# a) cold-start torch_dist -> HF
INPUT_DIR=$CKPT \
OUTPUT_DIR=/path/to/sft_hf \
ORIGIN_HF_DIR=/path/to/Qwen3-4B-Instruct-2507 \
    bash scripts/train/convert_torch_dist_to_hf.sh

# b) HF -> torch_dist (MODEL_CONFIG must match the model; MoE needs its config)
HF_CHECKPOINT=/path/to/sft_hf \
SAVE=/path/to/sft_torch_dist \
    bash scripts/train/convert_hf_to_torch_dist.sh
```

Then RL-train the teacher, initialized from that HF + torch_dist pair. The math (ReTool) teacher trains on [`baohao/math-train`](https://huggingface.co/datasets/baohao/math-train):

```bash
hf download baohao/math-train --repo-type dataset --local-dir /path/to/rl_data

MODEL=qwen3-4b \
HF_CHECKPOINT=/path/to/sft_hf \
REF_LOAD=/path/to/sft_torch_dist \
PROMPT_DATA=/path/to/rl_data/train.jsonl \
SAVE_DIR=/path/to/teacher_run \
    bash scripts/train/teacher_grpo_math.sh
```

`MODEL` selects config/parallelism as in cold start (`qwen3-30b` for the 30B-A3B teacher, which also sets its RL-specific rollout-engine, memory, and MoE settings). During training the on-policy rollouts are written to `SAVE_DIR/rollout_debug/` — that is the replayed-prefix pool consumed by student distillation in the next stage. There is no in-training eval; final accuracy is measured separately with `scripts/eval/math.sh`.

The **search teacher** is analogous but queries a live retriever and enables TIS — see [`docs/search.md`](docs/search.md#2-teacher-grpo).

### 3. ReOPD (ours)

ReOPD replaces the live rollouts with **replayed prefixes** from the teacher's own stage-2 rollouts, so the student never touches the environment.

**Step 3a — build the prefix pool.** Filter the teacher's rollouts and fan them into per-turn rows with the step-decay schedule (`ω(t; κ) = κ^t`, κ = 0.6):

```bash
python data/build_prefix_pool_math.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.jsonl \
    --output /path/to/math_prefix_pool.jsonl
```

See [`data/README.md`](data/README.md) for the filtering rules and every flag.

> **Or skip the build.** The prefix pools are released — one per teacher, so pick the one matching your `TEACHER`:
>
> | Teacher | Prefix pool | Rows |
> | --- | --- | --- |
> | Qwen3-4B-Instruct-2507 | [`baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL_Prefix) | 81,936 |
> | Qwen3-8B | [`baohao/Math_Qwen3-8B_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Math_Qwen3-8B_SFT-RL_Prefix) | 53,762 |
> | Qwen3-30B-A3B-Instruct-2507 | [`baohao/Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_Prefix) | 54,706 |
>
> ```bash
> hf download baohao/Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_Prefix \
>     --repo-type dataset --local-dir /path/to/pool
> ```

**Step 3b — distill.**

```bash
TEACHER=qwen3-30b STUDENT=qwen3-4b \
TEACHER_MODEL_PATH=/path/to/teacher_sft_rl_hf \
HF_CHECKPOINT=/path/to/student_sft_hf \
REF_LOAD=/path/to/student_sft_torch_dist \
PROMPT_DATA=/path/to/math_prefix_pool.jsonl \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/reopd_math.sh
```

The `TEACHER` / `STUDENT` presets are the same as the baseline in stage 4. What differs, beyond the prefix data:

| | ReOPD (stage 3) | OPD (stage 4) |
| --- | --- | --- |
| Student turns per sample | **1** (`TOOL_SANDBOX_MAX_TURNS=1`) | up to 16 |
| Tool calls during training | **0** (`TOOL_SANDBOX_MAX_TOOL_CALLS=0`) | up to 16 |
| Response / context cap | 4096 / 8192 | 8192 / — |
| Teacher serving | mem 0.8, 256 in-flight, 32k KV cap | mem 0.85, 128 in-flight, uncapped |

The one-turn, zero-tool-call setting is what makes ReOPD's rollouts 4–9× faster — the student answers the replayed prefix directly instead of driving the environment.

### 4. OPD (online baseline)

Distill the stage-2 teacher into the student, fully online. One command serves the teacher with SGLang, trains the student against it with the reverse-KL OPD loss (teacher logprobs are attached to `sample.teacher_log_probs`), and shuts the teacher down at the end.

OPD uses the **same prompts as teacher GRPO** ([`baohao/math-train`](https://huggingface.co/datasets/baohao/math-train)) — the student rolls out on them live and queries the teacher at every step:

```bash
TEACHER=qwen3-30b STUDENT=qwen3-4b \
TEACHER_MODEL_PATH=/path/to/teacher_sft_rl_hf \
HF_CHECKPOINT=/path/to/student_sft_hf \
REF_LOAD=/path/to/student_sft_torch_dist \
PROMPT_DATA=/path/to/rl_data/train.jsonl \
SAVE_DIR=/path/to/student_run \
    bash scripts/train/opd_math.sh
```

- **Teacher** = the `_SFT-RL` checkpoint from stage 2 (HF format), served on `TEACHER_GPUS` (default 4–7).
- **Student** = the `_SFT` cold-start checkpoint from stage 1, trained on `STUDENT_GPUS` (default 0–3).

`TEACHER` and `STUDENT` are set independently — any combination works. The paper's four pairs:

| Pair | Command | Teacher served as | Student optimizer offload |
| --- | --- | --- | --- |
| 4B → 4B | `TEACHER=qwen3-4b STUDENT=qwen3-4b` | TP1 × DP4 | off |
| 8B → 4B | `TEACHER=qwen3-8b STUDENT=qwen3-4b` | TP1 × DP4 | off |
| 30B → 4B | `TEACHER=qwen3-30b STUDENT=qwen3-4b` | TP2 × DP2 | off |
| 30B → 8B | `TEACHER=qwen3-30b STUDENT=qwen3-8b` | TP2 × DP2 | on |

`TEACHER` only picks the SGLang parallelism for the served teacher (TP × DP = 4 GPUs); `STUDENT` picks the model config (`qwen3-4B-Instruct-2507.sh` / `qwen3-8B.sh`) and whether the optimizer is CPU-offloaded.

Full documentation — teacher routing, multi-environment runs, and every environment variable — is in [`train/README.md`](train/README.md).

## 🎓 Evaluation

Math — one pipeline handles conversion (if needed), serving, and evaluation over all benchmarks:

```bash
# Ready HF checkpoint:
DP_SIZE=8 bash scripts/eval/math.sh /path/to/hf_model

# Megatron torch_dist checkpoints from a training run:
RUN_DIR=/path/to/run ORIGIN_HF_DIR=/path/to/base_hf \
    bash scripts/eval/math.sh iter_0000199 iter_0000219
```

The key settings (checkpoints, benchmarks, GPUs, outputs) are grouped at the top of the script and are all env-overridable, e.g. `DATASETS="aime24" NUM_SAMPLES_HARD=16 TP_SIZE=2 bash scripts/eval/math.sh ...`.

For **search** evaluation (retrieval QA on `baohao/search-test`, via `scripts/eval/search.sh`), see [`docs/search.md`](docs/search.md#-evaluation).

## 🤗 Trained Models

All trained models are in our [Hugging Face collection](https://huggingface.co/collections/baohao/reopd). The repo names encode the role, environment (`Math` = ReTool, `Search` = Search-R1, `Both` = multi-environment), and base model. In the multi-environment setting, the teachers are the same single-env `SFT-RL` models — only the student is trained on both environments:

| Role | Naming pattern | Example |
| --- | --- | --- |
| Cold start (stage 1, SFT) | `<Env>_<Base>_SFT` | [`baohao/Math_Qwen3-4B-Instruct-2507_SFT`](https://huggingface.co/baohao/Math_Qwen3-4B-Instruct-2507_SFT) |
| Teacher (stage 2, GRPO RL) | `<Env>_<Base>_SFT-RL` | [`baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL`](https://huggingface.co/baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL) |
| OPD student (online distillation baseline) | `OPD_<Teacher>_to_<Student>` | [`baohao/OPD_Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_to_Math_Qwen3-8B_SFT`](https://huggingface.co/baohao/OPD_Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_to_Math_Qwen3-8B_SFT) |
| **ReOPD student (ours)** | `ReOPD_<Teacher>_to_<Student>` | [`baohao/ReOPD_Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_to_Math_Qwen3-8B_SFT`](https://huggingface.co/baohao/ReOPD_Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_to_Math_Qwen3-8B_SFT) |
| SFT student (off-policy distillation baseline) | `SFT_<Student>_on_<Teacher>_trace` | [`baohao/SFT_Math_Qwen3-4B-Instruct-2507_SFT_on_Math_Qwen3-8B_SFT-RL_trace`](https://huggingface.co/baohao/SFT_Math_Qwen3-4B-Instruct-2507_SFT_on_Math_Qwen3-8B_SFT-RL_trace) |
| **Multi-env cold start** (student SFT'd on both envs) | `Both_<Base>_SFT` | [`baohao/Both_Qwen3-4B-Instruct-2507_SFT`](https://huggingface.co/baohao/Both_Qwen3-4B-Instruct-2507_SFT) |
| **Multi-env student** (distilled jointly from both teachers) | `<Method>_Math-Search_<Teacher>_to_Both_<Student>` | [`baohao/OPD_Math-Search_Qwen3-4B-Instruct-2507_SFT-RL_to_Both_Qwen3-4B-Instruct-2507_SFT`](https://huggingface.co/baohao/OPD_Math-Search_Qwen3-4B-Instruct-2507_SFT-RL_to_Both_Qwen3-4B-Instruct-2507_SFT) |

The **prefix pools** (stage-3 ReOPD data) are released alongside the models, named `<Env>_<Teacher>_SFT-RL_Prefix` — e.g. [`baohao/Search_Qwen3-8B_SFT-RL_Prefix`](https://huggingface.co/datasets/baohao/Search_Qwen3-8B_SFT-RL_Prefix). Point `PROMPT_DATA` at one to train ReOPD without rebuilding the pool.

To reproduce our results, download a model and point the eval pipeline at it:

```bash
hf download baohao/ReOPD_Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_to_Math_Qwen3-8B_SFT \
    --local-dir /path/to/model
bash scripts/eval/math.sh /path/to/model
```

## 📝 Citation

If you find ReOPD useful, please cite as:

```bibtex
@misc{liao2026reopd,
      title={Multi-Turn On-Policy Distillation with Prefix Replay},
      author={Baohao Liao and Hanze Dong and Christof Monz and Xinxing Xu and Li Dong and Furu Wei},
      year={2026},
      eprint={2607.04763},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2607.04763},
}
```

## 🙏 Acknowledgments

Our code is based on [slime](https://github.com/THUDM/slime) for training and [SGLang](https://github.com/sgl-project/sglang) for rollout and teacher serving. The math and search environments are adapted from [ReTool](https://arxiv.org/abs/2504.11536) and [Search-R1](https://github.com/PeterGriffinJin/Search-R1). We really appreciate their contributions to the community.
