"""Build the ReOPD replayed-prefix pool from math (ReTool) teacher rollouts.

The teacher's GRPO run (stage 2) dumps its on-policy rollouts to
``SAVE_DIR/rollout_debug/rollout_{id}.pt``. This script turns that pool into
per-turn ReOPD training rows:

1. **Load** every ``rollout_*.pt`` and keep the sampled trajectories.
2. **Filter** to well-formed trajectories: the final assistant turn must carry a
   non-empty ``\\boxed{...}`` answer, and the whole message list must pass the
   structural validator below (roles, tool-call schema, tool pairing, ...).
3. **Fan out** each surviving trajectory into one row per assistant turn `t`:
   the prompt is the teacher's prefix (everything before turn `t`, system
   message dropped), so the student generates turn `t` under teacher forcing.
4. **Subsample** turns with the paper's step-decay schedule
   ``ω(t; κ) = κ^t`` (``--kappa``, κ = 0.6 in the paper), which emphasizes
   early, low-shift prefixes.

Each output row follows the trainer's input contract:

    {"prompt": [...messages...], "label": "...",
     "metadata": {"assistant_turn_index": t, "total_assistant_turns": T}}

Usage:
    python data/build_prefix_pool_math.py \\
        --rollout-dir /path/to/teacher_run/rollout_debug \\
        --prompt-data /path/to/rl_data/train.jsonl \\
        --output /path/to/math_prefix_pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
ALLOWED_TOOL_NAMES = {"code_interpreter"}
# Matches \boxed{...} allowing one level of nested braces.
BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
# Raw chat-template tags must never leak into message content.
STRAY_TAG_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<tool_call>|</tool_call>|<tool_response>|</tool_response>"
)

Issue = tuple[str, str, str]  # (severity, code, detail)


def _is_str(x: Any) -> bool:
    return isinstance(x, str)


def validate_rollout(messages: list[dict]) -> list[Issue]:
    """Validate a rollout's ``messages``.

    Returns a list of ``(severity, code, detail)``; severity is "ERROR" or
    "WARN". An empty list means the trajectory is clean.
    """
    issues: list[Issue] = []

    if not isinstance(messages, list) or not messages:
        return [("ERROR", "EMPTY", "messages is empty or not a list")]

    # 1. role sequence -------------------------------------------------------
    if messages[0].get("role") != "system":
        issues.append(("WARN", "NO_SYSTEM", "first message is not 'system'"))

    last_assistant_idx = None
    for i, m in enumerate(messages):
        role = m.get("role")
        content = m.get("content")
        tcs = m.get("tool_calls")

        if role not in ALLOWED_ROLES:
            issues.append(("ERROR", "BAD_ROLE", f"msg[{i}] role={role!r}"))
            continue

        # content must be a string (None allowed only on assistant w/ tool_calls)
        if not _is_str(content) and not (role == "assistant" and tcs):
            issues.append(
                ("ERROR", "BAD_CONTENT_TYPE",
                 f"msg[{i}] role={role} content type={type(content).__name__}")
            )

        # no stray transcript tags (the system prompt legitimately contains them)
        if _is_str(content) and i != 0 and STRAY_TAG_RE.search(content):
            issues.append(
                ("ERROR", "STRAY_TAG",
                 f"msg[{i}] role={role} contains a raw chat-template tag "
                 "(likely a truncated/invalid generation)")
            )

        # 2. tool_calls schema ------------------------------------------------
        if role == "assistant":
            last_assistant_idx = i
            if tcs is not None:
                if not isinstance(tcs, list) or len(tcs) == 0:
                    issues.append(
                        ("ERROR", "BAD_TOOL_CALLS_TYPE",
                         f"msg[{i}] tool_calls must be a non-empty list, "
                         f"got {type(tcs).__name__}")
                    )
                else:
                    for j, tc in enumerate(tcs):
                        if not isinstance(tc, dict):
                            issues.append(("ERROR", "BAD_TOOL_CALL",
                                           f"msg[{i}].tool_calls[{j}] not dict"))
                            continue
                        if tc.get("type") != "function":
                            issues.append(("ERROR", "BAD_TOOL_TYPE",
                                           f"msg[{i}].tool_calls[{j}] type={tc.get('type')!r}"))
                        fn = tc.get("function")
                        if not isinstance(fn, dict):
                            issues.append(("ERROR", "BAD_FUNCTION",
                                           f"msg[{i}].tool_calls[{j}].function not dict"))
                            continue

                        name = fn.get("name")
                        args = fn.get("arguments")
                        if name not in ALLOWED_TOOL_NAMES:
                            issues.append(("WARN", "UNKNOWN_TOOL",
                                           f"msg[{i}].tool_calls[{j}].name={name!r}"))

                        # arguments must be a JSON object (str -> dict, or dict)
                        if isinstance(args, str):
                            try:
                                parsed = json.loads(args)
                            except Exception as e:  # noqa: BLE001 - report any parse failure
                                issues.append(("ERROR", "BAD_ARGS_JSON",
                                               f"msg[{i}].tool_calls[{j}].arguments "
                                               f"not valid JSON: {e}"))
                                parsed = None
                        elif isinstance(args, dict):
                            parsed = args
                        else:
                            issues.append(("ERROR", "BAD_ARGS_TYPE",
                                           f"msg[{i}].tool_calls[{j}].arguments "
                                           f"type={type(args).__name__}"))
                            parsed = None

                        if parsed is not None and name == "code_interpreter":
                            code = parsed.get("code")
                            if not isinstance(code, str) or not code.strip():
                                issues.append(("ERROR", "EMPTY_CODE",
                                               f"msg[{i}].tool_calls[{j}]"
                                               ".arguments.code empty/missing"))

                # 3. an assistant tool_call must be answered by a tool message
                if isinstance(tcs, list) and tcs:
                    nxt = messages[i + 1] if i + 1 < len(messages) else None
                    if nxt is None or nxt.get("role") != "tool":
                        issues.append(("ERROR", "TOOL_RESPONSE_MISSING",
                                       f"msg[{i}] assistant tool_call has no "
                                       "following 'tool' message"))

        # 4. tool messages must follow an assistant tool_call -------------------
        if role == "tool":
            prev = messages[i - 1] if i > 0 else None
            if not (prev and prev.get("role") == "assistant" and prev.get("tool_calls")):
                issues.append(("ERROR", "ORPHAN_TOOL",
                               f"msg[{i}] 'tool' message not preceded by an "
                               "assistant tool_call"))

    # 5. the last assistant turn must hold the final \boxed{} answer ----------
    if last_assistant_idx is None:
        issues.append(("ERROR", "NO_ASSISTANT", "no assistant message in rollout"))
    else:
        last = messages[last_assistant_idx]
        if last.get("tool_calls"):
            issues.append(("ERROR", "FINAL_IS_TOOL_CALL",
                           f"msg[{last_assistant_idx}] last assistant ends with a "
                           "tool_call instead of a final answer"))
        boxed = BOXED_RE.findall(last.get("content") or "")
        if not boxed:
            issues.append(("ERROR", "NO_BOXED",
                           f"msg[{last_assistant_idx}] last assistant has no "
                           "\\boxed{...} answer"))
        elif not boxed[-1].strip():
            issues.append(("ERROR", "EMPTY_BOXED",
                           f"msg[{last_assistant_idx}] last \\boxed{{}} is empty"))

    return issues


def is_valid(messages: list[dict], strict: bool = True) -> bool:
    """True if the trajectory passes validation.

    ``strict`` (the default, and what the paper used) also rejects warnings.
    """
    issues = validate_rollout(messages)
    if strict:
        return not issues
    return not any(sev == "ERROR" for sev, _, _ in issues)


def has_boxed(text: str) -> bool:
    return BOXED_RE.search(text or "") is not None


# ---------------------------------------------------------------------------
# Pool construction
# ---------------------------------------------------------------------------
def load_prompt_labels(prompt_data: Path) -> dict[str, Any]:
    """Map the user prompt text -> label, from the RL prompt file."""
    labels: dict[str, Any] = {}
    with open(prompt_data) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row["prompt"]
            # slime prompt files store a chat list; fall back to a raw string
            text = prompt[0]["content"] if isinstance(prompt, list) else prompt
            labels[text] = row["label"]
    return labels


def iter_rollout_files(rollout_dir: Path, limit: int | None) -> list[Path]:
    files = sorted(
        rollout_dir.glob("rollout_*.pt"),
        key=lambda p: int(re.search(r"rollout_(\d+)", p.name).group(1)),
    )
    if limit is not None:
        files = files[:limit]
    if not files:
        raise SystemExit(f"No rollout_*.pt files found in {rollout_dir}")
    return files


def collect_trajectories(files: list[Path]) -> tuple[list[list[dict]], dict[str, int]]:
    """Load rollouts and keep the ones that end in a \\boxed{} answer."""
    stats = {"loaded": 0, "no_boxed": 0, "kept": 0}
    kept: list[list[dict]] = []
    for path in tqdm(files, desc="loading rollouts"):
        data = torch.load(path, weights_only=False)
        for sample in data["samples"]:
            stats["loaded"] += 1
            messages = sample["messages"]
            if not messages or not has_boxed(messages[-1].get("content") or ""):
                stats["no_boxed"] += 1
                continue
            kept.append(messages)
            stats["kept"] += 1
    return kept, stats


def fan_out_prefixes(
    trajectories: list[list[dict]],
    kappa: float,
    rng: random.Random,
    exponent_offset: int = 0,
) -> list[tuple[list[dict], int, int]]:
    """Expand trajectories into (prefix, turn_index, total_turns) triples.

    Assistant turn ``t`` (0-indexed) is kept with probability
    ``kappa ** (t + exponent_offset)``. The paper's schedule is
    ``ω(t; κ) = κ^t`` (offset 0), so turn 0 is always kept; ``exponent_offset=1``
    reproduces the pool released with the paper, which applied one extra factor
    of κ — that only rescales the acceptance rate, not the relative shape.
    The prefix drops the system message, matching the trainer's input contract.
    """
    out: list[tuple[list[dict], int, int]] = []
    for messages in trajectories:
        total_turns = sum(1 for m in messages if m.get("role") == "assistant")
        if total_turns == 0:
            continue
        weights = [kappa ** (j + exponent_offset) for j in range(total_turns)]
        turn = 0
        for j, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            if rng.random() < weights[turn]:
                out.append((messages[1:j], turn, total_turns))
            turn += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build the ReOPD replayed-prefix pool from math teacher rollouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--rollout-dir", type=Path, required=True,
                    help="Teacher GRPO rollout_debug/ directory (holds rollout_*.pt)")
    ap.add_argument("--prompt-data", type=Path, required=True,
                    help="RL prompt jsonl used for teacher GRPO (supplies labels)")
    ap.add_argument("--output", type=Path, required=True, help="Output jsonl path")
    ap.add_argument("--kappa", type=float, default=0.6,
                    help="Step-decay base κ: turn t is kept with prob kappa**(t+offset)")
    ap.add_argument("--exponent-offset", type=int, default=0,
                    help="0 = the paper's schedule w(t)=kappa**t; 1 reproduces the "
                         "released math pool (one extra factor of kappa)")
    ap.add_argument("--limit-rollout-files", type=int, default=None,
                    help="Only read the first N rollout_*.pt files")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for turn subsampling")
    ap.add_argument("--keep-warnings", action="store_true",
                    help="Keep trajectories that only raise WARN-level issues")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    files = iter_rollout_files(args.rollout_dir, args.limit_rollout_files)
    trajectories, stats = collect_trajectories(files)

    valid = [m for m in trajectories if is_valid(m, strict=not args.keep_warnings)]
    stats["invalid"] = len(trajectories) - len(valid)

    prefixes = fan_out_prefixes(valid, args.kappa, rng, args.exponent_offset)

    labels = load_prompt_labels(args.prompt_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written, missing_label = 0, 0
    with open(args.output, "w") as f:
        for prefix, turn, total in prefixes:
            if not prefix:
                continue
            prompt_text = prefix[0].get("content")
            if prompt_text not in labels:
                missing_label += 1
                continue
            row = {
                "prompt": prefix,
                "label": labels[prompt_text],
                "metadata": {
                    "task": "retool",
                    "assistant_turn_index": turn,
                    "total_assistant_turns": total,
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(
        f"\nrollout files      : {len(files)}"
        f"\nsamples loaded     : {stats['loaded']}"
        f"\n  dropped, no boxed: {stats['no_boxed']}"
        f"\n  dropped, invalid : {stats['invalid']}"
        f"\ntrajectories kept  : {len(valid)}"
        f"\nprefixes sampled   : {len(prefixes)}  (kappa={args.kappa}, "
        f"offset={args.exponent_offset})"
        f"\n  dropped, no label: {missing_label}"
        f"\nrows written       : {written} -> {args.output}"
    )


if __name__ == "__main__":
    main()
