import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_filter.deduplicate import deduplicate, index, overlaps
from evaluation.compare import compare
from training.rollout_metrics import summarize


def trajectory(step, key, n, passed):
    return {
        "step": step,
        "trajectory_id": key,
        "included": True,
        "format_pass": True,
        "messages": [{"role": "assistant", "tool_calls": [{"id": i} for i in range(n)]}],
        "criteria": [{"weight": 25, "pass": True}, {"weight": 75, "pass": passed}],
    }


class MetricTests(unittest.TestCase):
    def test_effective_counts(self):
        rows = [
            trajectory(1, "a", 4, True),
            trajectory(1, "b", 1, False),
            {"step": 1, "included": False},
            trajectory(2, "a", 3, True),
        ]
        results = list(summarize(iter(rows), 0.2))
        self.assertEqual([r["effective_episodes"] for r in results], [2, 1])
        self.assertEqual([r["tool_call_nums"] for r in results], [2.5, 3])
        self.assertEqual([r["reward"] for r in results], [70, 100])

    def test_invalid_training_inputs(self):
        row = trajectory(1, "a", 1, True)
        for rows in (
            [row, row],
            [{"step": 1, "included": False}],
            [dict(row, criteria=[{"weight": 1, "pass": True}])],
            [dict(row, criteria=[{"weight": 100, "pass": "false"}])],
        ):
            with self.assertRaises(ValueError):
                list(summarize(rows, 0.1))
        row["messages"][0]["content"] = "<think>unfinished"
        self.assertEqual(next(summarize([row], 0.1))["reward"], 0)

    def test_paired(self):
        pairs = {}
        for i in range(6):
            common = dict(task=str(i), expected=20, complete=True, bank_sha256=str(i))
            pairs[str(i)] = [
                dict(common, per_case={str(k): 0.05 * k for k in range(20)}),
                dict(common, per_case={str(k): 0 for k in range(20)}),
            ]
        results = compare(pairs)
        self.assertAlmostEqual(results["0"]["p_holm"], results["0"]["p"] * 6)
        self.assertTrue(results["0"]["significant"])
        pairs["2"][0]["complete"] = False
        with self.assertRaises(ValueError):
            compare(pairs)

    def test_rouge(self):
        words = tuple(map(str, range(20)))
        self.assertFalse(overlaps(words[:17] + ("x",) * 3, [index(words)]))
        self.assertTrue(overlaps(words[:18] + ("x",) * 2, [index(words)]))
        self.assertFalse(overlaps(words[::-1], [index(words)]))
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "held").write_text(json.dumps({"question": "Who discovered X?"}) + "\n")
            (d / "train").write_text(
                json.dumps(
                    {
                        "qas": [
                            {"qa": {"question": "who discovered x"}},
                            {"qa": {"question": "Unrelated study"}},
                        ]
                    }
                )
                + "\n"
            )
            self.assertEqual(
                deduplicate(d / "train", [d / "held"], d / "out"), {"kept": 1, "dropped": 1}
            )
            self.assertEqual(len(json.loads((d / "out").read_text())["qas"]), 1)
