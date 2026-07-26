"""Build the ReOPD replayed-prefix pool from search (Search-R1) teacher rollouts.

Search counterpart of ``build_prefix_pool_math.py``. The pipeline is the same —
load the teacher's stage-2 rollouts, filter, fan out into per-turn rows, and
subsample turns with the step-decay schedule — but the Search-R1 format differs
from ReTool in three ways:

* Tool calls are **inline** in the assistant content (``<tool_call>{...}</tool_call>``)
  rather than structured ``tool_calls`` entries; the tool is ``search`` and its
  ``arguments.query`` must be non-empty.
* Assistant turns sometimes leak a ``<|im_end|>`` marker, which is stripped
  before validation (and in the stored prefixes).
* Rows carry the Search-R1 reward fields (``reward_model.ground_truth.target``,
  ``golden_answers``, ...), so the pool is written as **parquet**, not jsonl.

Usage:
    python data/build_prefix_pool_search.py \\
        --rollout-dir /path/to/teacher_run/rollout_debug \\
        --prompt-data /path/to/rl_data/train.parquet \\
        --output /path/to/search_prefix_pool.parquet
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
ALLOWED_TOOL_NAMES = {"search"}
BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
# <tool_call> tags are legitimate inline syntax here, so only these leak.
STRAY_TAG_RE = re.compile(r"<\|im_start\|>|<tool_response>|</tool_response>")
ASSISTANT_END_RE = re.compile(r"<\|im_end\|>")

Issue = tuple[str, str, str]  # (severity, code, detail)


def _is_str(x: Any) -> bool:
    return isinstance(x, str)


def strip_assistant_im_end(messages: list[dict], *, in_place: bool = False) -> list[dict]:
    """Remove leaked ``<|im_end|>`` markers from assistant message content."""
    cleaned = messages if in_place else copy.deepcopy(messages)
    for message in cleaned:
        if message.get("role") == "assistant" and isinstance(message.get("content"), str):
            message["content"] = ASSISTANT_END_RE.sub("", message["content"]).rstrip()
    return cleaned


def _parse_inline_tool_calls(content: str) -> tuple[list[dict[str, Any]], list[str]]:
    calls, errors = [], []
    for match in INLINE_TOOL_CALL_RE.finditer(content):
        raw = match.group(1).strip()
        try:
            parsed = json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - report any parse failure
            errors.append(f"invalid JSON in <tool_call>: {exc}")
            continue
        if not isinstance(parsed, dict):
            errors.append("<tool_call> payload is not a JSON object")
            continue
        calls.append(parsed)
    return calls, errors


def _validate_search_call(call: dict[str, Any], location: str) -> list[Issue]:
    issues: list[Issue] = []
    name = call.get("name")
    if name not in ALLOWED_TOOL_NAMES:
        issues.append(("WARN", "UNKNOWN_TOOL", f"{location}.name={name!r}"))

    args = call.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception as exc:  # noqa: BLE001
            issues.append(("ERROR", "BAD_ARGS_JSON",
                           f"{location}.arguments not valid JSON: {exc}"))
            return issues
    if not isinstance(args, dict):
        issues.append(("ERROR", "BAD_ARGS_TYPE",
                       f"{location}.arguments type={type(args).__name__}"))
        return issues

    query = args.get("query")
    if name == "search" and (not isinstance(query, str) or not query.strip()):
        issues.append(("ERROR", "EMPTY_QUERY", f"{location}.arguments.query empty/missing"))
    return issues


def _assistant_tool_calls(message: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Search-R1 inline calls, falling back to structured ``tool_calls`` if present."""
    content = message.get("content")
    if isinstance(content, str):
        calls, errors = _parse_inline_tool_calls(content)
        if calls or errors:
            return calls, errors

    structured = message.get("tool_calls")
    if isinstance(structured, list):
        calls, errors = [], []
        for tool_call in structured:
            if not isinstance(tool_call, dict):
                errors.append("structured tool_call is not dict")
                continue
            function = tool_call.get("function")
            if isinstance(function, dict):
                calls.append({"name": function.get("name"),
                              "arguments": function.get("arguments")})
            else:
                errors.append("structured tool_call.function is not dict")
        return calls, errors
    return [], []


def validate_rollout(messages: list[dict], *, strip_im_end: bool = True) -> list[Issue]:
    """Validate Search-R1 rollout messages.

    Returns ``(severity, code, detail)`` tuples; an empty list means clean.
    Leaked assistant ``<|im_end|>`` markers are removed before the checks.
    """
    if not isinstance(messages, list) or not messages:
        return [("ERROR", "EMPTY", "messages is empty or not a list")]

    checked = strip_assistant_im_end(messages) if strip_im_end else messages
    issues: list[Issue] = []

    if checked[0].get("role") != "system":
        issues.append(("WARN", "NO_SYSTEM", "first message is not 'system'"))

    last_assistant_idx = None
    calls_by_idx: dict[int, list[dict[str, Any]]] = {}

    for i, message in enumerate(checked):
        role = message.get("role")
        content = message.get("content")

        if role not in ALLOWED_ROLES:
            issues.append(("ERROR", "BAD_ROLE", f"msg[{i}] role={role!r}"))
            continue
        if not _is_str(content):
            issues.append(("ERROR", "BAD_CONTENT_TYPE",
                           f"msg[{i}] role={role} content type={type(content).__name__}"))
            continue
        if i != 0 and STRAY_TAG_RE.search(content):
            issues.append(("ERROR", "STRAY_TAG",
                           f"msg[{i}] role={role} contains a raw chat-template/"
                           "tool-response tag"))
        if not strip_im_end and role == "assistant" and ASSISTANT_END_RE.search(content):
            issues.append(("ERROR", "ASSISTANT_IM_END",
                           f"msg[{i}] assistant content contains <|im_end|>"))

        if role == "assistant":
            last_assistant_idx = i
            calls, parse_errors = _assistant_tool_calls(message)
            for err in parse_errors:
                issues.append(("ERROR", "BAD_INLINE_TOOL_CALL", f"msg[{i}] {err}"))
            if calls:
                calls_by_idx[i] = calls
                for j, call in enumerate(calls):
                    issues.extend(_validate_search_call(call, f"msg[{i}].tool_call[{j}]"))
                nxt = checked[i + 1] if i + 1 < len(checked) else None
                if nxt is None or nxt.get("role") != "tool":
                    issues.append(("ERROR", "TOOL_RESPONSE_MISSING",
                                   f"msg[{i}] assistant tool_call has no following "
                                   "'tool' message"))

        if role == "tool":
            prev = checked[i - 1] if i > 0 else None
            if not (prev and prev.get("role") == "assistant" and calls_by_idx.get(i - 1)):
                issues.append(("ERROR", "ORPHAN_TOOL",
                               f"msg[{i}] 'tool' message not preceded by an assistant "
                               "inline tool_call"))

    if last_assistant_idx is None:
        issues.append(("ERROR", "NO_ASSISTANT", "no assistant message in rollout"))
    else:
        last = checked[last_assistant_idx]
        last_calls, _ = _assistant_tool_calls(last)
        if last_calls:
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


def is_valid(messages: list[dict], strict: bool = True, *, strip_im_end: bool = True) -> bool:
    """True if the trajectory passes validation.

    ``strict`` (the default, and what the paper used) also rejects warnings.
    """
    issues = validate_rollout(messages, strip_im_end=strip_im_end)
    if strict:
        return not issues
    return not any(sev == "ERROR" for sev, _, _ in issues)


def has_boxed(text: str) -> bool:
    return BOXED_RE.search(text or "") is not None


# ---------------------------------------------------------------------------
# Pool construction
# ---------------------------------------------------------------------------
def load_prompt_rows(prompt_data: Path) -> dict[str, Any]:
    """Map the user prompt text -> the full RL row (labels + reward fields)."""
    df = pd.read_parquet(prompt_data)
    rows: dict[str, Any] = {}
    for _, row in df.iterrows():
        prompt = row["prompt"]
        text = prompt[0]["content"] if len(prompt) else None
        if text is not None:
            rows[text] = row
    return rows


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
    """Load rollouts, strip leaked ``<|im_end|>``, keep those ending in \\boxed{}."""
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
            kept.append(strip_assistant_im_end(messages))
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
    ``ω(t; κ) = κ^t`` (offset 0), so turn 0 is always kept.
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
        description="Build the ReOPD replayed-prefix pool from search teacher rollouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--rollout-dir", type=Path, required=True,
                    help="Teacher GRPO rollout_debug/ directory (holds rollout_*.pt)")
    ap.add_argument("--prompt-data", type=Path, required=True,
                    help="RL prompt parquet used for teacher GRPO (supplies reward fields)")
    ap.add_argument("--output", type=Path, required=True, help="Output parquet path")
    ap.add_argument("--kappa", type=float, default=0.6,
                    help="Step-decay base κ: turn t is kept with prob kappa**(t+offset). "
                         "The paper uses a single κ=0.6 across tasks")
    ap.add_argument("--exponent-offset", type=int, default=0,
                    help="0 = the paper's schedule w(t)=kappa**t")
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

    prompt_rows = load_prompt_rows(args.prompt_data)
    records, missing = [], 0
    for prefix, turn, total in prefixes:
        if not prefix:
            continue
        prompt_text = prefix[0].get("content")
        row = prompt_rows.get(prompt_text)
        if row is None:
            missing += 1
            continue
        target = list(row["reward_model"]["ground_truth"]["target"])
        records.append({
            "id": row["id"],
            "question": row["question"],
            "golden_answers": list(row["golden_answers"]),
            "data_source": row["data_source"],
            "prompt": prefix,
            "ability": row["ability"],
            "reward_model": {"ground_truth": {"target": target}, "style": "rule"},
            "extra_info": {"ground_truth": {"target": target}, "style": "rule"},
            "metadata": {
                "task": "search-r1",
                "assistant_turn_index": turn,
                "total_assistant_turns": total,
            },
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(args.output)

    print(
        f"\nrollout files      : {len(files)}"
        f"\nsamples loaded     : {stats['loaded']}"
        f"\n  dropped, no boxed: {stats['no_boxed']}"
        f"\n  dropped, invalid : {stats['invalid']}"
        f"\ntrajectories kept  : {len(valid)}"
        f"\nprefixes sampled   : {len(prefixes)}  (kappa={args.kappa}, "
        f"offset={args.exponent_offset})"
        f"\n  dropped, no label: {missing}"
        f"\nrows written       : {len(records)} -> {args.output}"
    )


if __name__ == "__main__":
    main()
