# Data Preparation

Scripts that turn a pool of teacher trajectories into ReOPD training data.

## Released prefix pools

If you only want to train ReOPD, you can skip this step entirely — the pools built
for the paper are on the Hub, one per teacher:

| Environment | Teacher | Pool | Rows | Format |
| --- | --- | --- | --- | --- |
| Math | Qwen3-4B-Instruct-2507 | `baohao/Math_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` | 81,936 | jsonl |
| Math | Qwen3-8B | `baohao/Math_Qwen3-8B_SFT-RL_Prefix` | 53,762 | jsonl |
| Math | Qwen3-30B-A3B-Instruct-2507 | `baohao/Math_Qwen3-30B-A3B-Instruct-2507_SFT-RL_Prefix` | 54,706 | jsonl |
| Search | Qwen3-4B-Instruct-2507 | `baohao/Search_Qwen3-4B-Instruct-2507_SFT-RL_Prefix` | 144,504 | parquet |
| Search | Qwen3-8B | `baohao/Search_Qwen3-8B_SFT-RL_Prefix` | 141,365 | parquet |

```bash
hf download baohao/Search_Qwen3-8B_SFT-RL_Prefix --repo-type dataset --local-dir /path/to/pool
```

Point the distillation run's `PROMPT_DATA` at the downloaded file. The rest of this
page documents how those pools were built, if you want to regenerate them.

## Prefix-pool construction

ReOPD reuses the teacher's RL rollouts as replayed prefixes. Stage-2 teacher GRPO
dumps them to `SAVE_DIR/rollout_debug/rollout_*.pt`; one builder per environment
turns that pool into per-turn ReOPD rows — `build_prefix_pool_math.py` (ReTool)
and `build_prefix_pool_search.py` (Search-R1):

```bash
python data/build_prefix_pool_math.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.jsonl \
    --output /path/to/math_prefix_pool.jsonl
```

The script:

1. **Loads** every `rollout_*.pt` and drops trajectories whose final assistant
   turn has no `\boxed{...}` answer.
2. **Filters** the rest through a structural validator — allowed roles, tool-call
   schema (`code_interpreter` with non-empty `code`), every tool call answered by
   a `tool` message, no orphan tool messages, no raw chat-template tags leaking
   into content, and a non-empty final `\boxed{}` that is not itself a tool call.
3. **Fans out** each surviving trajectory of `K` assistant turns into per-turn
   rows (turn `t` = the student generates turn `t` given the teacher's turns
   `1..t-1` and all recorded observations as prompt; the system message is
   dropped).
4. **Subsamples** turns with the paper's step-decay schedule `ω(t; κ) = κ^t`
   (`--kappa`, κ = 0.6), emphasizing early, low-shift prefixes. Turn 0 is always
   kept; turn `t` is kept with probability `κ^t`.

Useful flags: `--kappa` (decay base κ), `--seed` (subsampling RNG),
`--limit-rollout-files` (read only the first N shards), `--keep-warnings`
(accept trajectories that raise only WARN-level issues), `--exponent-offset`
(0 = the paper's `κ^t`; 1 applies one extra factor of κ). A summary of how many
samples were dropped at each stage is printed at the end.

### Search (Search-R1)

```bash
python data/build_prefix_pool_search.py \
    --rollout-dir /path/to/teacher_run/rollout_debug \
    --prompt-data /path/to/rl_data/train.parquet \
    --output /path/to/search_prefix_pool.parquet
```

Same four steps and flags, adapted to the Search-R1 format:

| | Math (ReTool) | Search (Search-R1) |
| --- | --- | --- |
| Tool calls | structured `tool_calls` (`code_interpreter`, non-empty `code`) | **inline** `<tool_call>{...}</tool_call>` in content (`search`, non-empty `query`) |
| Cleanup | — | leaked `<\|im_end\|>` stripped from assistant turns before validation and in the stored prefixes |
| Step decay | identical: `ω(t; κ) = κ^t`, κ = 0.6 | identical: `ω(t; κ) = κ^t`, κ = 0.6 |
| I/O | jsonl in / jsonl out | parquet in / parquet out |
| Row fields | `prompt`, `label`, `metadata` | `id`, `question`, `golden_answers`, `data_source`, `prompt`, `ability`, `reward_model`, `extra_info`, `metadata` |

Both writers tag `metadata.task` (`retool` / `search-r1`), which the multi-teacher
trainer uses to route each row to the right teacher when the pools are combined.

Each output row follows the trainer's input contract (see `train/README.md`):

```json
{"prompt": [{"role": "user", "content": "..."}, {"role": "assistant", "...": "..."}],
 "label": "...",
 "metadata": {"task": "retool", "assistant_turn_index": 1, "total_assistant_turns": 3}}
```

Point the distillation run's `PROMPT_DATA` (or `RETOOL_PROMPT_DATA`) at this file
to train ReOPD instead of online OPD.

## Prompt mixing

`train/src/prepare_mixed_data.py` combines a math file and a search file into one
JSONL with `metadata.task` routing. It is used twice in the multi-environment
setting:

- **Stage 3 (ReOPD)** — merge the two *prefix pools* into the single file that
  `reopd_both.sh` reads as `PROMPT_DATA`:

  ```bash
  python train/src/prepare_mixed_data.py \
      --retool-data /path/to/math_prefix_pool.jsonl \
      --search-data /path/to/search_prefix_pool.parquet \
      --output /path/to/both_prefix_pool.jsonl
  ```

- **Stage 4 (OPD baseline)** — merge the two *RL prompt* files, or skip it and
  let `opd_both.sh` mix them at rollout time via `MixedTaskDataSource`.

`--max-retool` / `--max-search` cap either side to change the ratio; `--seed`
(default 42) controls the shuffle. See [`../train/README.md`](../train/README.md)
for every flag.
