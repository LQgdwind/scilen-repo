"""Paired two-sided Wilcoxon tests with Holm correction across six benchmarks."""

import argparse
import json
import math
from pathlib import Path

from scipy.stats import wilcoxon


def compare(pairs):
    if len(pairs) != 6:
        raise ValueError("Supply one comparison per benchmark (six total)")
    results = {}
    tasks = set()
    for name, (left, right) in pairs.items():
        if not left["complete"] or not right["complete"]:
            raise ValueError(f"Incomplete run: {name}")
        if (
            not left["bank_sha256"]
            or left["bank_sha256"] != right["bank_sha256"]
            or left["task"] != right["task"]
        ):
            raise ValueError(f"Benchmark mismatch: {name}")
        if left["task"] in tasks:
            raise ValueError("Duplicate benchmark in comparison")
        tasks.add(left["task"])
        a, b = left["per_case"], right["per_case"]
        if (
            not a
            or a.keys() != b.keys()
            or len(a) != left["expected"]
            or len(b) != right["expected"]
        ):
            raise ValueError(f"Unpaired cases: {name}")
        diff = [a[k] - b[k] for k in sorted(a)]
        if not all(map(math.isfinite, diff)):
            raise ValueError("Non-finite score")
        p = float(wilcoxon(diff, alternative="two-sided").pvalue) if any(diff) else 1.0
        results[name] = {"n": len(diff), "p": p}
    adjusted = 0.0
    for index, row in enumerate(sorted(results.values(), key=lambda r: r["p"])):
        adjusted = min(1.0, max(adjusted, row["p"] * (len(results) - index)))
        row.update(p_holm=adjusted, significant=adjusted < 0.05)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "manifest", type=Path, help="JSON mapping six names to pairs of summary paths"
    )
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    pairs = {
        k: [json.loads((args.manifest.parent / path).read_text(encoding="utf-8")) for path in paths]
        for k, paths in spec.items()
    }
    print(json.dumps(compare(pairs), indent=2, allow_nan=False))
