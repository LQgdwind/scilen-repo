"""Aggregate fully judged rollouts, grouped by global optimizer step."""

import argparse
import json
import math
import re
from itertools import groupby
from pathlib import Path


def number(value, maximum):
    if type(value) not in (int, float) or not 0 <= value <= maximum:
        raise ValueError(f"Expected a number in [0, {maximum}]")
    return value


def closed_tags(text):
    stack = []
    for end, tag in re.findall(r"<(/?)(think|tool_call)>", text):
        if end:
            if not stack or stack.pop() != tag:
                return False
        else:
            stack.append(tag)
    return not stack


def measure(rollout, format_weight):
    """The judge provides a binary decision for each weighted criterion."""
    fmt = rollout["format_pass"]
    if type(fmt) is not bool:
        raise ValueError("format_pass must be boolean")
    criteria = rollout["criteria"]
    if not criteria or any(type(r["pass"]) is not bool for r in criteria):
        raise ValueError("Expected boolean criterion results")
    weights = [number(r["weight"], 100) for r in criteria]
    if not math.isclose(math.fsum(weights), 100, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Rubric weights must sum to 100")
    rubric = math.fsum(w for w, row in zip(weights, criteria) if row["pass"])
    messages = rollout["messages"]
    if not isinstance(messages, list):
        raise ValueError("Expected a message list")
    assistants = [m for m in messages if m["role"] == "assistant"]
    if not assistants:
        raise ValueError("Missing assistant turns")
    calls = 0
    for m in assistants:
        actions = m.get("tool_calls") or []
        if not isinstance(actions, list) or any(not isinstance(a, dict) for a in actions):
            raise ValueError("Expected structured tool calls")
        text = m.get("content") or ""
        if not closed_tags(text):
            fmt = False
            rubric = 0.0
        # Structured calls take precedence over their text serialization.
        calls += len(actions) if actions else text.count("<tool_call>")
    reward = format_weight * 100 * int(fmt) + (1 - format_weight) * rubric
    return calls, reward


def summarize(records, format_weight):
    number(format_weight, 1)
    last = -1
    for step, group in groupby(records, key=lambda row: row["step"]):
        if type(step) is not int or step <= last:
            raise ValueError("Sort records by nonnegative integer step")
        last = step
        seen = set()
        scores = []
        calls = 0
        for row in group:
            if type(row["included"]) is not bool:
                raise ValueError("included must be boolean")
            if not row["included"]:
                continue
            key = row["trajectory_id"]
            if type(key) not in (str, int) or key == "" or key in seen:
                raise ValueError(f"Missing or duplicate trajectory ID at step {step}")
            seen.add(key)
            n, r = measure(row, format_weight)
            calls += n
            scores.append(r)
        if not scores:
            raise ValueError(f"No eligible rollouts at step {step}")
        yield {
            "step": step,
            "effective_episodes": len(scores),
            "total_tool_calls": calls,
            "tool_call_nums": calls / len(scores),
            "reward": math.fsum(scores) / len(scores),
            "format_weight": format_weight,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format-weight", type=float, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as src, args.output.open("x", encoding="utf-8") as dst:
        for row in summarize(
            (json.loads(line) for line in src if line.strip()), args.format_weight
        ):
            dst.write(json.dumps(row, allow_nan=False) + "\n")
