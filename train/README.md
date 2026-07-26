# Training reference

Code in `train/src/` and every variable the run scripts read. For step-by-step walkthroughs start with the guides: [math](../README.md#-training) · [search](../docs/search.md#-training) · [multi-environment](../docs/multi_env.md#-training).

All four stages go through the same slime/GRPO trainer. Distillation routes per sample on `metadata.task`:

- `retool` → ReTool tool rollouts, Math-DAPO reward, the Retool teacher.
- `search-r1` → Search-R1 search rollouts, exact-match QA reward, the Search-R1 teacher.
- The student is updated by slime/GRPO with teacher logprobs in `sample.teacher_log_probs`.

## Layout

```text
train/
  requirements.txt                  # extras for this folder
  configs/sglang_multiteacher.example.yaml
  src/
    generate_with_multiteacher_opd.py   # routing, teacher scoring, per-task metrics
    generate_with_retool.py             # math rollout
    generate_with_search.py             # search rollout
    mixed_data_source.py                # two-file runtime mixing
    prepare_mixed_data.py               # deterministic pre-combine
    google_search_server.py             # optional Google/Serper backend
    local_search_server.py              # local retriever client
    qa_em_format.py                     # exact-match QA reward
    tool_sandbox.py                     # Python sandbox

scripts/train/                      # run scripts (add src/ to PYTHONPATH automatically)
  convert_{hf_to_torch_dist,torch_dist_to_hf,all_to_torch_dist}.sh
  cold_start.sh                     # 1
  teacher_grpo_{math,search}.sh     # 2
  reopd_{math,search,both}.sh       # 3  (ours)
  opd_{math,search,both}.sh         # 4  (baseline)
```

slime hook names: `generate_with_multiteacher_opd.{generate,reward_func,post_process_rewards}`, `mixed_data_source.MixedTaskDataSource`.

## Environment

Python 3.9+ plus the full training stack (PyTorch/CUDA, Ray, SGLang, slime, Megatron-LM). From the repo root:

```bash
git submodule update --init --recursive
python -m pip install -r train/requirements.txt
```

CUDA, PyTorch, Ray, SGLang and Megatron-LM are intentionally unpinned — they should match your cluster image and the slime checkout.

## Script reference

Every script validates its inputs on startup and names what's missing, so a wrong path fails in seconds rather than after model loading. All resume from `SAVE_DIR` via `--load`; the two multi-env scripts accept `CLEAN_SAVE_DIR=1` to wipe it first, and nothing is deleted by default.

| Stage | Script | Required | Notes |
| --- | --- | --- | --- |
| — | `convert_all_to_torch_dist.sh` | one of `QWEN3_{4B,8B,30B}_HF` | Converts the paper's base models; copies the non-thinking tokenizer to Qwen3-8B-Base. |
| — | `convert_hf_to_torch_dist.sh` | `HF_CHECKPOINT`, `SAVE` | Single checkpoint. `MODEL_CONFIG` must match the model. |
| — | `convert_torch_dist_to_hf.sh` | `INPUT_DIR`, `OUTPUT_DIR`, `ORIGIN_HF_DIR` | Reads the architecture from `common.pt`, so needs no `MODEL_CONFIG`. |
| 1 | `cold_start.sh` | `HF_CHECKPOINT`, `REF_LOAD`, `PROMPT_DATA`, `SAVE_DIR` | Shared by all environments — only the data differs. `MODEL` preset picks config/TP/EP/offload. 3 epochs. |
| 2 | `teacher_grpo_math.sh` | same | Rollouts land in `SAVE_DIR/rollout_debug/` and become the prefix pool. |
| 2 | `teacher_grpo_search.sh` | same + `DATA_DIR` | Also starts the two retrievers; TIS on (`USE_TIS=0` to disable). |
| **3** | **`reopd_math.sh`** | `TEACHER_MODEL_PATH`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | **Ours.** Prefix pool as `PROMPT_DATA`; one turn, zero tool calls. Serves the teacher. |
| **3** | **`reopd_search.sh`** | same + `DATA_DIR` | Prefix pool; `SEARCH_R1_MAX_TURNS=1`. Starts retrievers + teacher. |
| **3** | **`reopd_both.sh`** | both `*_TEACHER_MODEL_PATH` (or `SGLANG_CONFIG`), `HF_CHECKPOINT`, `REF_LOAD`, `PROMPT_DATA`, `SAVE_DIR` | One merged pool; teachers are frozen models in `--sglang-config` (actor 4 + 2 + 2 GPUs). Retrievers must already run. |
| 4 | `opd_math.sh` | `TEACHER_MODEL_PATH`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | Online baseline. `MIXED_TASK_ORDER=retool`, up to 16 turns. |
| 4 | `opd_search.sh` | same + `DATA_DIR` | Online baseline. Starts retrievers; `MIXED_TASK_ORDER=search-r1`. |
| 4 | `opd_both.sh` | both `*_TEACHER_MODEL_PATH`, both `*_PROMPT_DATA`, `HF_CHECKPOINT`, `REF_LOAD`, `SAVE_DIR` | Online baseline. Serves both teachers (GPUs 4,5 and 6,7); mixes the two prompt files 1:1. |

## Data options

**Pre-combined** — one file where every row has `prompt`, `label`, `metadata.task`:

```bash
python train/src/prepare_mixed_data.py \
  --retool-data /path/to/math.jsonl --retool-input-key prompt --retool-label-key label \
  --search-data /path/to/search.parquet --search-input-key prompt --search-label-key reward_model \
  --output /path/to/mixed.jsonl
```

`--max-retool` / `--max-search` limit either side, `--seed` (42) the shuffle, `--no-shuffle` preserves order. Dotted keys work, e.g. `--search-label-key reward_model.ground_truth`.

**Two-file runtime mixing** — `mixed_data_source.MixedTaskDataSource` interleaves during rollout. Set `RETOOL_PROMPT_DATA` and `SEARCH_R1_PROMPT_DATA` (plus the `*_INPUT_KEY` / `*_LABEL_KEY` pairs) and pick a ratio with `MIXED_TASK_ORDER`: `retool,search-r1` = 1:1, `retool,search-r1,search-r1` = 1:2, `retool` = the math-only ablation through the same OPD code path.

## Search backend

```bash
export SEARCH_URL=http://127.0.0.1:8000/retrieve,http://127.0.0.1:8001/retrieve
```

Comma-separated endpoints are round-robin load balanced with failover. Responses must follow the Search-R1 format:

```json
{"result": [[{"document": {"contents": "\"Title\"\nDocument text"}}]]}
```

`src/google_search_server.py` covers the original Google/Serper path; the released scripts use the local backend.

## Teacher routing

Each task needs a frozen SGLang teacher serving `/generate` with `return_logprob=true`. Three ways to point at one, checked in order:

1. **Explicit URLs** — `RETOOL_TEACHER_URL` / `SEARCH_R1_TEACHER_URL` (what the single-env scripts set after launching their own server).
2. **JSON map** — `MULTITEACHER_OPD_TEACHER_URLS='{"retool":"http://host:13141/generate","search-r1":"http://host:13142/generate"}'`.
3. **Frozen models in `--sglang-config`** — slime manages them and routes by name (`retool_teacher`, `search_r1_teacher`; override with `RETOOL_TEACHER_MODEL_NAME` / `SEARCH_R1_TEACHER_MODEL_NAME`).

For (3), `reopd_both.sh` renders the config for you from `RETOOL_TEACHER_MODEL_PATH` and `SEARCH_R1_TEACHER_MODEL_PATH`. To write one by hand, copy `configs/sglang_multiteacher.example.yaml`, fill in `model_path`, and export `SGLANG_CONFIG`. The models must sum to `--rollout-num-gpus` (slime asserts this).

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `HF_CHECKPOINT` | required | Student HF checkpoint (rollout + tokenizer). |
| `REF_LOAD` | required | Student torch_dist checkpoint for Megatron/slime. |
| `SAVE_DIR` | required | Checkpoints, logs, rollout state, debug dumps. |
| `PROMPT_DATA` | required | RL prompts for stages 1, 2, 4; the prefix pool for stage 3. |
| `RETOOL_PROMPT_DATA` / `SEARCH_R1_PROMPT_DATA` | required by `opd_both.sh` | The two files for runtime mixing. |
| `MODEL` / `TEACHER` / `STUDENT` | `qwen3-4b` | Presets for config, parallelism, offload, teacher TP × DP. |
| `MODEL_CONFIG` | from the preset | Override the model-args file (`scripts/models/`). |
| `MEGATRON_ROOT` | `/root/Megatron-LM` | Megatron checkout added to `PYTHONPATH` (its location in the slime image). |
| `MIXED_TASK_ORDER` | `retool,search-r1` | Runtime mixing order and ratio. |
| `SEARCH_URL` | `http://127.0.0.1:8000/retrieve` | Retrieval endpoint(s). |
| `START_RETRIEVER` / `START_*_TEACHER` | `1` | Set `0` to reuse running servers (then set the matching URL). |
| `MULTITEACHER_OPD_USE_TASK_REWARD` | `0` in all released scripts | `1` = task reward + OPD; `0` = pure OPD, task reward logged only (the paper). |
| `MULTITEACHER_OPD_{RETOOL,SEARCH_R1}_MAX_INFLIGHT` | `64` | Per-teacher request concurrency cap. |
| `MULTITEACHER_OPD_TEACHER_*_TIMEOUT` | see source | Request, connect, socket-read, total-budget, retry controls. |
| `TOOL_SANDBOX_BACKEND` | `subprocess` | Math code execution. `jupyter` needs `jupyter_client` configured. |
| `TOOL_SANDBOX_CONCURRENCY` | `128` math / `64` multi-env | Max concurrent code executions. |
| `TOOL_SANDBOX_MAX_TURNS` | `16` OPD / `1` ReOPD | Max math turns per sample. |
| `TOOL_SANDBOX_MAX_TOOL_CALLS` | `16` OPD / `0` math ReOPD | Max tool calls per sample — zero is what makes ReOPD environment-free. |
| `SEARCH_R1_MAX_TURNS` | `4` OPD / `1` ReOPD | Max search turns per sample. |
| `GENERATE_SAMPLE_TIMEOUT` | `600` | Wall-clock timeout for one multi-turn rollout sample. |
| `OPD_KL_COEF` / `KL_LOSS_COEF` / `LR` | `1.0` / `0.0` / `1e-6` | OPD reverse-KL weight, GRPO KL penalty, learning rate. |
| `WANDB_KEY` | unset | Passed as `--wandb-key` when set; `USE_WANDB=0` disables logging. |
| `CLEAN_SAVE_DIR` | `0` | `1` wipes `SAVE_DIR` before training (multi-env scripts). |

## Metrics and troubleshooting

`post_process_rewards()` logs per task: `rollout/{retool,search_r1}_sample_count`, `_task_score_mean`, `_train_reward_mean`, plus `rollout/retool_tool_call_count_mean`.

| Symptom | Fix |
| --- | --- |
| `No teacher route configured` | Set the teacher URLs or `SGLANG_CONFIG`. |
| `missing teacher logprobs` | Teacher scoring failed for some samples — lower the in-flight caps or raise the timeouts. |
| Search failures from `local_search_server.py` | Check `SEARCH_URL` and the retriever response format. |

## Reproduction checklist

Record with every result: commit SHA · `HF_CHECKPOINT` + `REF_LOAD` · both teacher checkpoints · data files, key names and `prepare_mixed_data.py --seed` · `MIXED_TASK_ORDER` · `MULTITEACHER_OPD_USE_TASK_REWARD` · GPU allocation (student, rollout engines, teachers, TP, DP) · `MODEL_CONFIG`, `OPD_KL_COEF`, `KL_LOSS_COEF`, `LR`, `GLOBAL_BATCH_SIZE`, `ROLLOUT_BATCH_SIZE`, `N_SAMPLES_PER_PROMPT` · search endpoint(s) and corpus version.
