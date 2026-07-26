# Training reference

Reference for the training code in `train/src/` and every environment variable the
run scripts read. For the step-by-step walkthroughs start with the guides instead:
[math](../README.md#-training) · [search](../docs/search.md#-training) ·
[multi-environment](../docs/multi_env.md#-training).

All four stages go through the same slime/GRPO trainer. Distillation stages route
per sample by `metadata.task`:

- `metadata.task == "retool"` uses Retool-style tool rollouts, Math-DAPO reward, and the Retool teacher.
- `metadata.task == "search-r1"` uses Search-R1 search rollouts, exact-match QA reward, and the Search-R1 teacher.
- The student model is updated by slime/GRPO with OPD teacher logprobs attached in `sample.teacher_log_probs`.

## Repository Layout

```text
train/
  README.md                         # This reproduction guide
  requirements.txt                  # Extra Python dependencies for this release folder
  configs/
    sglang_multiteacher.example.yaml
  src/
    generate_with_multiteacher_opd.py
    generate_with_retool.py
    generate_with_search.py
    mixed_data_source.py
    prepare_mixed_data.py
    google_search_server.py
    local_search_server.py
    qa_em_format.py
    tool_sandbox.py

# Run scripts live at the repo root:
scripts/train/
  convert_hf_to_torch_dist.sh       # HF -> Megatron torch_dist
  convert_torch_dist_to_hf.sh       # Megatron torch_dist -> HF
  convert_all_to_torch_dist.sh      # all paper base models at once
  cold_start.sh                     # 1. cold start (SFT), all environments
  teacher_grpo_math.sh              # 2. teacher GRPO, math
  teacher_grpo_search.sh            # 2. teacher GRPO, search (starts retrievers)
  reopd_math.sh                     # 3. ReOPD, math
  reopd_search.sh                   # 3. ReOPD, search
  reopd_both.sh                     # 3. ReOPD, math + search jointly
  opd_math.sh                       # 4. OPD baseline, math
  opd_search.sh                     # 4. OPD baseline, search
  opd_both.sh                       # 4. OPD baseline, math + search jointly
```

`scripts/train/` automatically adds `src/` to `PYTHONPATH`, so the slime custom hook names remain:

```text
generate_with_multiteacher_opd.generate
generate_with_multiteacher_opd.reward_func
generate_with_multiteacher_opd.post_process_rewards
mixed_data_source.MixedTaskDataSource
```

## Environment

This folder assumes Python 3.9+ and the full ReOPD training environment: PyTorch with CUDA, Ray, SGLang, slime, Megatron-LM, and the repo submodules.

From the repo root:

```bash
git submodule update --init --recursive
python -m pip install -r train/requirements.txt
```

If you use the project Dockerfile or an existing training image, install this requirements file on top of that image. It intentionally does not pin CUDA, PyTorch, Ray, SGLang, or Megatron-LM because those should match the cluster image and slime checkout used for training.

## Data Options

You can run with either a pre-combined JSONL file or two original task files that are mixed at rollout time.

### Option A: Pre-combined JSONL

Build one JSONL where every row has `prompt`, `label`, and `metadata.task`:

```bash
python train/src/prepare_mixed_data.py \
  --retool-data /path/to/dapo-math.jsonl \
  --retool-input-key prompt \
  --retool-label-key label \
  --search-data /path/to/nq_hotpotqa_train.parquet \
  --search-input-key prompt \
  --search-label-key reward_model \
  --output /path/to/retool_search_mixed.jsonl
```

The output format is:

```json
{"prompt": "...", "label": "...", "metadata": {"task": "retool"}}
{"prompt": "...", "label": {"ground_truth": ["..."]}, "metadata": {"task": "search-r1"}}
```

Useful flags:

- `--max-retool` and `--max-search` limit either side for smoke tests.
- `--seed` controls the shuffle seed. The default is `42`.
- `--no-shuffle` preserves input order.
- Dotted keys are supported, for example `--search-label-key reward_model.ground_truth`.

### Option B: Two-file Runtime Mixing

Set both task data files and let `mixed_data_source.MixedTaskDataSource` interleave samples during rollout:

```bash
export RETOOL_PROMPT_DATA=/path/to/dapo-math.jsonl
export SEARCH_R1_PROMPT_DATA=/path/to/nq_hotpotqa_train.parquet

export RETOOL_INPUT_KEY=prompt
export RETOOL_LABEL_KEY=label
export SEARCH_R1_INPUT_KEY=prompt
export SEARCH_R1_LABEL_KEY=reward_model

# Repeating a task changes the ratio.
export MIXED_TASK_ORDER=retool,search-r1
```

Examples:

- `MIXED_TASK_ORDER=retool,search-r1` gives roughly 1:1.
- `MIXED_TASK_ORDER=retool,search-r1,search-r1` gives roughly 1:2.
- `MIXED_TASK_ORDER=retool` runs the Retool-only ablation through the same OPD code path.

## Search Backend

Search-R1 rollouts default to local retrieval:

```bash
export SEARCH_URL=http://127.0.0.1:8000/retrieve
```

Multiple local retrievers can be comma-separated. Requests are round-robin load balanced with failover:

```bash
export SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve
```

The retriever response is expected to follow the Search-R1 retrieval server format:

```json
{"result": [[{"document": {"contents": "\"Title\"\nDocument text"}}]]}
```

`src/google_search_server.py` is included for the original Search-R1 Google/Serper path, but the released scripts use the local backend by default.

## Teacher Routing

Each task needs a frozen SGLang teacher that accepts `/generate` with `return_logprob=true`.

### External Teacher URLs

Start teacher servers separately and pass their URLs:

```bash
export RETOOL_TEACHER_URL=http://127.0.0.1:13141/generate
export SEARCH_R1_TEACHER_URL=http://127.0.0.1:13142/generate
```

### Slime Multi-model SGLang Config

Alternatively, edit the example config and let slime manage frozen teacher models:

```bash
cp train/configs/sglang_multiteacher.example.yaml \
   train/configs/sglang_multiteacher.yaml

# Edit model_path entries, then:
export SGLANG_CONFIG=/path/to/ReOPD/train/configs/sglang_multiteacher.yaml
```

`reopd_both.sh` does this for you: give it `RETOOL_TEACHER_MODEL_PATH` and
`SEARCH_R1_TEACHER_MODEL_PATH` and it renders the config into `SAVE_DIR`. The
models in the config must sum to `--rollout-num-gpus` (slime asserts this).

The default frozen model names are:

- `retool_teacher`
- `search_r1_teacher`

Override them with `RETOOL_TEACHER_MODEL_NAME` and `SEARCH_R1_TEACHER_MODEL_NAME` if your SGLang config uses different names.

You can also provide a JSON map:

```bash
export MULTITEACHER_OPD_TEACHER_URLS='{"retool":"http://host:13141/generate","search-r1":"http://host:13142/generate"}'
```

## Script Reference

Every script validates its inputs on startup and exits with a message naming any
variable you forgot, so a missing path fails in seconds rather than after model
loading. Stage numbers match the protocol in the guides.

| Stage | Script | Required variables | Notes |
| --- | --- | --- | --- |
| — | `convert_all_to_torch_dist.sh` | at least one of `QWEN3_4B_HF` / `QWEN3_8B_HF` / `QWEN3_30B_HF` | Converts the paper's base models to torch_dist; copies the non-thinking tokenizer to Qwen3-8B-Base. |
| — | `convert_hf_to_torch_dist.sh` | `HF_CHECKPOINT`, `SAVE` | Single checkpoint, either direction of the stage-2 round trip. `MODEL_CONFIG` must match the model. |
| — | `convert_torch_dist_to_hf.sh` | `INPUT_DIR`, `OUTPUT_DIR`, `ORIGIN_HF_DIR` | Reads the architecture from `common.pt`, so it needs no `MODEL_CONFIG`. |
| 1 | `cold_start.sh` | `HF_CHECKPOINT`, `REF_LOAD`, `PROMPT_DATA`, `SAVE_DIR` | Shared by all three environments — only the data differs. `MODEL` preset picks config/TP/EP/offload. 3 epochs. |
| 2 | `teacher_grpo_math.sh` | `HF_CHECKPOINT`, `REF_LOAD`, `PROMPT_DATA`, `SAVE_DIR` | Serves nothing; rollouts land in `SAVE_DIR/rollout_debug/` and become the prefix pool. |
| 2 | `teacher_grpo_search.sh` | same | Also starts the two retrievers and enables TIS (`USE_TIS=0` to disable). |
| **3** | **`reopd_math.sh`** | `TEACHER_MODEL_PATH`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | **The paper's method.** Prefix pool as `PROMPT_DATA`; one turn, zero tool calls. Serves the Retool teacher. |
| **3** | **`reopd_search.sh`** | same + `DATA_DIR` | Prefix pool; `SEARCH_R1_MAX_TURNS=1`. Starts retrievers + teacher. |
| **3** | **`reopd_both.sh`** | `RETOOL_TEACHER_MODEL_PATH`, `SEARCH_R1_TEACHER_MODEL_PATH` (or `SGLANG_CONFIG`), `HF_CHECKPOINT`, `REF_LOAD`, `PROMPT_DATA`, `SAVE_DIR` | One merged pool; both teachers are frozen models in `--sglang-config` (actor 4 GPUs + 2 + 2). Retrievers must already be running. |
| 4 | `opd_math.sh` | `TEACHER_MODEL_PATH`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | Online baseline. `MIXED_TASK_ORDER=retool`, up to 16 turns. Teacher on `TEACHER_GPUS`, student on `STUDENT_GPUS`. |
| 4 | `opd_search.sh` | same + `DATA_DIR` | Online baseline. Starts retrievers; `MIXED_TASK_ORDER=search-r1`. |
| 4 | `opd_both.sh` | both teacher paths, `RETOOL_PROMPT_DATA`, `SEARCH_R1_PROMPT_DATA`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | Online baseline. Serves both teachers (GPUs 4,5 and 6,7), mixes the two prompt files 1:1. |

All of them resume from `SAVE_DIR` via `--load`. The two multi-environment scripts
accept `CLEAN_SAVE_DIR=1` to wipe it first; nothing is deleted by default.

## Important Environment Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `HF_CHECKPOINT` | script-specific | Student Hugging Face checkpoint used by rollout and tokenizer loading. |
| `REF_LOAD` | script-specific | Torch-dist checkpoint loaded by Megatron/slime. |
| `SAVE_DIR` | script-specific | Output directory for checkpoints, logs, rollout state, and debug rollout dumps. |
| `MODEL_CONFIG` | derived from `MODEL` / `STUDENT` | Model argument file to source (configs live in `scripts/models/`). Set it only to override the preset. |
| `PROMPT_DATA` | required | Prompt file: the RL prompts for stages 1, 2 and 4; the replayed-prefix pool for stage 3. |
| `RETOOL_PROMPT_DATA` | required by `opd_both.sh` | Math input file for two-file runtime mixing. |
| `SEARCH_R1_PROMPT_DATA` | required by `opd_both.sh` | Search input file for two-file runtime mixing. |
| `MIXED_TASK_ORDER` | `retool,search-r1` | Runtime mixing order and ratio. |
| `SEARCH_URL` | `http://127.0.0.1:8000/retrieve` | Local retrieval endpoint or comma-separated endpoints. |
| `RETOOL_TEACHER_URL` | empty or launched URL | Retool teacher `/generate` endpoint. |
| `SEARCH_R1_TEACHER_URL` | empty or launched URL | Search-R1 teacher `/generate` endpoint. |
| `MULTITEACHER_OPD_USE_TASK_REWARD` | `0` in all released scripts | `1` trains on task reward plus OPD; `0` logs task reward but returns zero train reward for pure OPD (what the paper uses). |
| `MULTITEACHER_OPD_RETOOL_MAX_INFLIGHT` | global teacher limit | Retool teacher request concurrency cap. |
| `MULTITEACHER_OPD_SEARCH_R1_MAX_INFLIGHT` | global teacher limit | Search-R1 teacher request concurrency cap. |
| `MULTITEACHER_OPD_TEACHER_*_TIMEOUT` | see source | Teacher request, connect, socket-read, total-budget, and retry controls. |
| `TOOL_SANDBOX_BACKEND` | `subprocess` | Retool code execution backend. Use `jupyter` only when `jupyter_client` is installed and configured. |
| `TOOL_SANDBOX_CONCURRENCY` | `128` (math) / `64` (multi-env) | Max concurrent Retool code executions. |
| `TOOL_SANDBOX_MAX_TURNS` | `16` (OPD) / `1` (ReOPD) | Max Retool turns per sample. |
| `TOOL_SANDBOX_MAX_TOOL_CALLS` | `16` (OPD) / `0` (math ReOPD) | Max Retool tool calls per sample. Zero is what makes ReOPD environment-free. |
| `MEGATRON_ROOT` | `/root/Megatron-LM` | Megatron-LM checkout added to `PYTHONPATH` (its location in the slime image). |
| `WANDB_KEY` | unset | Passed through as `--wandb-key` when set; `USE_WANDB=0` disables logging entirely. |
| `SEARCH_R1_MAX_TURNS` | `4` (OPD) / `1` (ReOPD) | Max Search-R1 tool turns. The ReOPD scripts set 1 — the student answers the replayed prefix in a single turn. |
| `GENERATE_SAMPLE_TIMEOUT` | `600` | Wall-clock timeout in seconds for one Retool multi-turn rollout sample. |

## Outputs and Metrics

Training writes to `SAVE_DIR`. The cluster-style scripts also set:

```bash
ROLLOUT_DEBUG_DIR=${SAVE_DIR}/rollout_debug
```

The multi-teacher post-process step logs:

- `rollout/retool_sample_count`
- `rollout/search_r1_sample_count`
- `rollout/retool_task_score_mean`
- `rollout/search_r1_task_score_mean`
- `rollout/retool_train_reward_mean`
- `rollout/search_r1_train_reward_mean`
- `rollout/retool_tool_call_count_mean`

Warnings to watch for:

- `No teacher route configured`: set teacher URLs or `SGLANG_CONFIG`.
- `missing teacher logprobs`: teacher scoring failed for some samples; lower in-flight caps or increase teacher timeouts.
- Search failures from `local_search_server.py`: check `SEARCH_URL` and retriever response format.

## Reproduction Checklist

Record these with every result:

- Git branch and commit SHA.
- Student base checkpoint: `HF_CHECKPOINT` and `REF_LOAD`.
- Retool teacher checkpoint and Search-R1 teacher checkpoint.
- Data files, data key names, and `prepare_mixed_data.py --seed` if using pre-combined data.
- `MIXED_TASK_ORDER`.
- `MULTITEACHER_OPD_USE_TASK_REWARD`.
- GPU allocation for student, rollout engines, teachers, tensor parallelism, and data parallelism.
- `MODEL_CONFIG`, `OPD_KL_COEF`, `KL_LOSS_COEF`, `LR`, `GLOBAL_BATCH_SIZE`, `ROLLOUT_BATCH_SIZE`, and `N_SAMPLES_PER_PROMPT`.
- Search backend endpoint(s) and corpus/version.

## Implementation Notes

- `src/generate_with_multiteacher_opd.py::generate()` routes rollout generation by task.
- `src/generate_with_multiteacher_opd.py::reward_func()` computes the task reward and asks the matching teacher for token logprobs.
- `src/generate_with_multiteacher_opd.py::post_process_rewards()` writes `sample.teacher_log_probs`, preserves GRPO reward normalization, and emits per-task metrics.
- `src/mixed_data_source.py` supports runtime interleaving without building a combined file.
- `src/prepare_mixed_data.py` is the deterministic pre-combine path for release artifacts.

The Retool and Search-R1 task implementations are adapted from their upstream examples; source files retain the upstream references in comments where applicable.
