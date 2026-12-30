"""SSB evidence tests: real plot rendering, no remote model or database."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from evaluation.chart_evidence import MARKER, visible_output, visual_evidence
from evaluation.local_agent import Agent
from evaluation.PlotTools import (
    BarChartTool,
    LineChartTool,
    PieChartTool,
    ScatterPlotTool,
)
from text_benchmark.judge import ThreeMetricTextJudge
from vis_benchmark.judge import ThreeMetricVisJudge


def call(name, args, key="plot"):
    return {
        "id": key,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def turn(calls, results):
    return [{"role": "assistant", "tool_calls": calls}] + [
        {"role": "tool", "tool_call_id": key, "content": value}
        for key, value in results
    ]


def bar(values):
    return {"title": "Results", "data": {"labels": ["A", "B"], "values": values}}


def prompt(messages, cls=ThreeMetricVisJudge):
    row = {
        "question": "Which is higher?",
        "model_answer": "<answer>B</answer>",
        "conversations": messages,
    }
    request = cls(client=Mock())._construct_prompt(row, {})
    return json.loads(request[1]["content"])


class ChartEvidenceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def render(self, cls, args):
        tool = cls(output_dir=self.folder)
        msg = SimpleNamespace(
            channel=None, content=[SimpleNamespace(text=json.dumps(args))]
        )

        async def send():
            return [reply.content[0].text async for reply in tool._process(msg)]

        (text,) = asyncio.run(send())
        self.assertIn(MARKER, text)
        return text

    def test_reversed_bars_change_only_data(self):
        requests = []
        for values in ([1, 9], [9, 1]):
            args = bar(values)
            text = self.render(BarChartTool, args)
            msgs = turn([call("BarChart", args)], [("plot", text)])
            request = prompt(msgs)
            (plot,) = request["charts"]
            self.assertEqual(plot["chart_type"], "BarChart")
            self.assertEqual(plot["source"], "renderer")
            self.assertEqual(plot["chart_data"], args["data"])
            self.assertNotIn(str(self.folder), json.dumps(request))
            self.assertEqual(request["retrieved_evidence"], [])
            requests.append(request)
            # Model feedback stays compact. The full log remains intact.
            live = Agent._get_pruned_messages(None, msgs)
            self.assertNotIn(MARKER, live[1]["content"])
            self.assertIn(MARKER, msgs[1]["content"])
            self.assertNotIn("charts", prompt(msgs, ThreeMetricTextJudge))
        self.assertNotEqual(*requests)
        for request in requests:
            del request["charts"][0]["chart_data"]
        self.assertEqual(*requests)
        self.assertEqual(len(list(self.folder.glob("*.png"))), 2)

    def test_all_panels_in_call_order(self):
        cases = [
            (
                LineChartTool,
                {
                    "title": "L",
                    "x_label": "Year",
                    "y_label": "Score",
                    "data": {
                        "labels": [2022, 2023],
                        "datasets": [
                            {"label": "A", "values": [2.5, 4]},
                            {"label": "B", "values": [4, 1]},
                        ],
                    },
                },
            ),
            (PieChartTool, bar([3, 7])),
            (
                ScatterPlotTool,
                {
                    "title": "S",
                    "data": {
                        "points": [{"label": "Q", "x": 1.2, "y": -1}, {"x": 2, "y": 4}]
                    },
                },
            ),
            (
                BarChartTool,
                dict(
                    bar([-2.1, 3.4]),
                    orientation="horizontal",
                    x_label="Category",
                    y_label="Loss",
                ),
            ),
        ]
        calls = [call("PaperInfo", {"id": "1"}, "paper")]
        outputs = [("paper", "Evidence")]
        for i, (tool, args) in enumerate(cases):
            calls.append(call(tool.get_tool_name(), args, str(i)))
            outputs.append((str(i), self.render(tool, args)))
        data = prompt(turn(calls, reversed(outputs)))
        self.assertEqual(data["retrieved_evidence"], ["Evidence"])
        self.assertEqual(
            [c["chart_data"] for c in data["charts"]], [v["data"] for _, v in cases]
        )
        self.assertEqual(
            [c["chart_type"] for c in data["charts"]],
            [t.get_tool_name() for t, _ in cases],
        )
        last = data["charts"][-1]
        self.assertEqual((last["x_label"], last["y_label"]), ("Loss", "Category"))
        self.assertEqual(data["charts"][0]["x_label"], "Year")

    def test_legacy_render_and_reused_id_on_new_turn(self):
        args = bar([1, 2])
        header = visible_output(self.render(BarChartTool, args))
        calls = [call("BarChart", args)]
        old = turn(calls, [("plot", header)])
        failed = turn(calls, [("plot", "Error: Missing data")])
        row = prompt(failed + old)
        self.assertEqual(
            row["charts"][0], {"status": "failed", "chart_type": "BarChart"}
        )
        self.assertEqual(row["charts"][1]["source"], "legacy_call")
        self.assertEqual(row["charts"][1]["chart_data"], args["data"])
        self.assertEqual(row["retrieved_evidence"], [])
        self.assertEqual(prompt([])["charts"], [])

    def test_bad_records_never_reach_judge(self):
        args = bar([1, 2])
        output = self.render(BarChartTool, args)
        calls = [call("BarChart", args)]
        bad = [
            turn(calls, []),
            turn(calls * 2, [("plot", output)]),
            turn(calls, [("other", output)]),
            turn([], [("plot", output)]),
            turn(calls, [("plot", output), ("plot", output)]),
            turn(calls, [("plot", "not rendered")]),
            turn([call("BarChart", bar([2, 1]))], [("plot", output)]),
            turn([call("PieChart", args)], [("plot", output)]),
            turn(calls, [("plot", output + "invalid")]),
        ]
        client = Mock()
        judge = ThreeMetricVisJudge(client=client)
        metrics = {
            key: {"weight": 1 / 3, "rubrics": [{"description": "ok", "weight": 1}]}
            for key in ["ACS", "QAS", "FGS"]
        }
        for msgs in bad:
            with self.subTest(msgs=msgs):
                item = {"question": "q", "model_answer": "A", "conversations": msgs}
                _, result, valid = judge._process_item(
                    (0, json.dumps(item)), {"q": metrics}
                )
                self.assertFalse(valid)
                self.assertIsNone(result["judge_scores"]["overall_score"])
        client.chat.completions.create.assert_not_called()

    def test_failure_retry_cannot_leak_unrendered_values(self):
        bad = bar([500, 900])
        good = bar([5, 9])
        msgs = turn([call("BarChart", bad)], [("plot", "Error: write failed")])
        msgs += turn(
            [call("BarChart", good)], [("plot", self.render(BarChartTool, good))]
        )
        payload = prompt(msgs)
        self.assertEqual(
            [c["status"] for c in payload["charts"]], ["failed", "rendered"]
        )
        self.assertNotIn("500", json.dumps(payload))
        self.assertEqual(payload["charts"][1]["chart_data"]["values"], [5, 9])

    def test_invalid_values_in_legacy_data(self):
        header = visible_output(self.render(BarChartTool, bar([1, 2])))
        for values in ([True, 0], [float("nan"), 2], [1], [], ["9", "1"]):
            with self.assertRaises(ValueError):
                visual_evidence(
                    turn([call("BarChart", bar(values))], [("plot", header)])
                )
