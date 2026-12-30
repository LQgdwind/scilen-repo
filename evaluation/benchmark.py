"""Run and aggregate the five independent local evaluations."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from benchmark_judge import TASKS, normalize_question, read_cases, validate_metrics
from text_benchmark.judge import ThreeMetricTextJudge
from vis_benchmark.judge import ThreeMetricVisJudge

JUDGES = {"text": ThreeMetricTextJudge, "vis": ThreeMetricVisJudge}
AGENTS = {
    "qwen3-30b": "qwen3-30b_eval.py",
    "qwen3": "qwen3_eval.py",
    "qwq": "qwq_eval.py",
    "qwen2-5": "qwen2-5-eval.py",
}


def audit_bank(task, bank):
    rows = list(read_cases(bank))
    bad = []
    for case in rows:
        try:
            validate_metrics(task, case["metrics"])
        except (KeyError, ValueError, TypeError, AttributeError):
            bad.append(case["case_id"])
    missing = sum(not r["gold_answer"] for r in rows)
    return {
        "task": task,
        "questions": len(rows),
        "missing_references": missing,
        "invalid_rubric_lines": bad,
        "complete": len(rows) == 500 and not bad and not missing,
    }


def read_run(path, task, cases, seed):
    valid = {}
    seen = set()
    no_reference = 0
    settings = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line)
            q = normalize_question(obj["question"])
            if obj["seed"] != seed or q in seen or q not in cases or obj["case_id"] != cases[q]:
                raise ValueError(f"Inconsistent seed or case in {path}")
            seen.add(q)
            settings.add(
                (
                    obj["model"],
                    obj["judge_model"],
                    obj["temperature"],
                    obj["top_p"],
                    obj["max_tokens"],
                )
            )
            no_reference += int(not obj["has_reference"])
            result = obj["judge_scores"]
            if result["overall_score"] is not None:
                values = {
                    "overall": result["overall_score"],
                    **{k: result["metric_scores"][k] for k in TASKS[task]},
                }
                if any(
                    type(v) not in (float, int) or not 0 <= v <= 1.00000001 for v in values.values()
                ):
                    raise ValueError("Scores outside [0,1]")
                valid[q] = values
    if seen != cases.keys() or len(settings) != 1:
        raise ValueError(f"Missing rows or mixed model settings in {path}")
    return valid, no_reference, settings.pop()


def aggregate(directory, task, bank, seeds):
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Exactly five distinct seeds required")
    cases = {normalize_question(r["question"]): r["case_id"] for r in read_cases(bank)}
    run_data = [read_run(directory / f"{s}.scores.jsonl", task, cases, s) for s in seeds]
    if len({r[2] for r in run_data}) != 1:
        raise ValueError("Inconsistent model settings between runs")
    valid_sets = [r[0] for r in run_data]
    shared = sorted(set.intersection(*(set(v) for v in valid_sets)), key=cases.get)
    missing = [r[1] for r in run_data]
    settings = run_data[0][2]
    result = {
        "task": task,
        "seeds": seeds,
        "expected": len(cases),
        "model": settings[0],
        "judge": settings[1],
        "temperature": settings[2],
        "top_p": settings[3],
        "max_tokens": settings[4],
        "bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "valid_per_run": [len(v) for v in valid_sets],
        "missing_references": missing,
        "common_valid": len(shared),
        "complete": len(shared) == len(cases) == 500 and not any(missing),
        "excluded_case_ids": sorted(cases[q] for q in set(cases) - set(shared)),
        "scores_on_common_cases": {},
    }
    if shared:
        for k in ["overall", *TASKS[task]]:
            values = [mean(run[q][k] for q in shared) for run in valid_sets]
            result["scores_on_common_cases"][k] = {
                "by_seed": values,
                "mean": mean(values),
                "sample_sd": stdev(values),
            }
    result["per_case"] = {
        str(cases[q]): mean(run[q]["overall"] for run in valid_sets) for q in shared
    }
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run(args):
    script = HERE / AGENTS[args.agent]
    bank = args.bank or ROOT / f"{args.task}_benchmark" / f"{args.task}_benchmark.jsonl"
    coverage = audit_bank(args.task, bank)
    if args.audit_only:
        return coverage
    if args.require_reference and not coverage["complete"]:
        raise ValueError(f"Incomplete benchmark inputs: {coverage}")
    if not coverage["complete"]:
        print(f"Incomplete benchmark inputs: {coverage}", file=sys.stderr)
    if args.output is None:
        raise ValueError("Supply an output directory")
    seeds = args.seeds
    if len(set(seeds)) != 5:
        raise ValueError("Seeds must be distinct")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if not args.aggregate_only:
        judge = JUDGES[args.task](
            model=os.getenv("JUDGE_MODEL", "Qwen/Qwen3-30B-A3B"),
            max_workers=args.workers,
            require_reference=args.require_reference,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            traj = args.output / f"{seed}.trajectories.jsonl"
            cmd = [
                sys.executable,
                str(script),
                "--mode",
                "eval",
                "--qa_path",
                str(bank),
                "--out_path",
                str(traj),
                "--workers",
                str(args.workers),
                "--seed",
                str(seed),
            ]
            rc = subprocess.run(cmd, check=False).returncode
            if rc not in (0, 2) or not traj.exists():
                raise RuntimeError(f"Evaluation failed at seed {seed}")
            judge.process_file(traj, bank, args.output / f"{seed}.scores.jsonl")
    return aggregate(args.output, args.task, bank, seeds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=JUDGES)
    p.add_argument("output", nargs="?", type=Path)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--agent", choices=AGENTS, default="qwen3-30b")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--bank", type=Path)
    p.add_argument("--seeds", type=int, nargs=5, default=[0, 1, 2, 3, 4])
    p.add_argument("--require-reference", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    result = run(p.parse_args())
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))
    if not result["complete"]:
        raise SystemExit(2)
