# Data Preparation

Turning teacher trajectories into ReOPD training data.

## Released prefix pools

Skip this page entirely if you just want to train — the paper's pools are on the Hub, one per teacher:

| Env | Teacher | Pool | Rows | Format |
| --- | --- | --- | --- | --- |
| Math | Qwen3-4B-Instruct-2507 | `baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` | 81,936 | jsonl |
| Math | Qwen3-8B | `baohao/Math_Qwen3-8B_SFT-RL_Prefix` | 53,762 | jsonl |
| Math | Qwen3-30B-A3B-Instruct-2507 | `baohao/Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_Prefix` | 54,706 | jsonl |
| Search | Qwen3-4B-Instruct-2507 | `baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` | 144,504 | parquet |
| Search | Qwen3-8B | `baohao/Search_Qwen3-8B_SFT-RL_Prefix` | 141,365 | parquet |

```bash
hf download baohao/Search_Qwen3-8B_SFT-RL_Prefix --repo-type dataset --local-dir /path/to/pool
```

Point the distillation run's `PROMPT_DATA` at the downloaded file.

## Prefix-pool construction

Stage-2 teacher GRPO dumps its rollouts to `SAVE_DIR/rollout_debug/rollout_*.pt`. One builder per environment turns that into per-turn ReOPD rows:

```bash
python data/build_prefix_pool_math.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.jsonl \
    --output /path/to/math_prefix_pool.jsonl

python data/build_prefix_pool_search.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.parquet \
    --output /path/to/search_prefix_pool.parquet
```

Four steps:

1. **Load** every `rollout_*.pt`.
2. **Filter** through a structural validator — allowed roles, tool-call schema, every tool call answered by a `tool` message, no orphan tool messages, no raw chat-template tags leaking into content, non-empty final `\boxed{}`.
3. **Fan out** each surviving trajectory of `K` assistant turns into per-turn rows: turn `t` = the student generates turn `t` given the teacher's turns `1..t-1` and all recorded observations (the system message is dropped).
4. **Subsample** with the paper's step decay `ω(t; κ) = κ^t`, κ = 0.6 — turn 0 is always kept, turn `t` with probability `κ^t`.

Flags: `--kappa` (decay base), `--seed`, `--limit-rollout-files` (first N shards only), `--keep-warnings` (accept WARN-only trajectories), `--exponent-offset` (0 = the paper's `κ^t`; 1 adds one extra factor of κ). A per-stage drop summary is printed at the end.

Where the two builders differ:

| | Math (ReTool) | Search (Search-R1) |
| --- | --- | --- |
| Tool calls | structured `tool_calls` (`code_interpreter`, non-empty `code`) | **inline** `<tool_call>{...}</tool_call>` in content (`search`, non-empty `query`) |
| Cleanup | — | leaked `<\|im_end\|>` stripped from assistant turns |
| I/O | jsonl → jsonl | parquet → parquet |
| Row fields | `prompt`, `label`, `metadata` | + `id`, `question`, `golden_answers`, `data_source`, `ability`, `reward_model`, `extra_info` |

Both tag `metadata.task` (`retool` / `search-r1`), which routes each row to the right teacher when pools are combined. Output rows follow the trainer's contract:

```json
{"prompt": [{"role": "user", "content": "..."}, {"role": "assistant", "...": "..."}],
 "label": "...",
 "metadata": {"task": "retool", "assistant_turn_index": 1, "total_assistant_turns": 3}}
```

## Prompt mixing

`train/src/prepare_mixed_data.py` combines a math file and a search file into one JSONL with `metadata.task` routing. Used twice in the multi-environment setting:

- **Stage 3 (ReOPD)** — merge the two *prefix pools* into the single file `reopd_both.sh` reads as `PROMPT_DATA`:

  ```bash
  python train/src/prepare_mixed_data.py \
      --retool-data /path/to/math_prefix_pool.jsonl \
      --search-data /path/to/search_prefix_pool.parquet \
      --output /path/to/both_prefix_pool.jsonl
  ```

- **Stage 4 (OPD)** — merge the two *RL prompt* files, or skip it and let `opd_both.sh` mix them at rollout time via `MixedTaskDataSource`.

`--max-retool` / `--max-search` cap either side; `--seed` (default 42) controls the shuffle. All flags: [`../train/README.md`](../train/README.md).
