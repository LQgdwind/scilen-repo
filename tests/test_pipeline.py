"""Exercise the real SDK and toolbox with in-memory model and database responses."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from openai import OpenAI

from benchmark_judge import read_cases
from evaluation.benchmark import aggregate
from evaluation.local_agent import run_cases
from evaluation.qwen3_eval import Qwen3EvaluatorTool
from text_benchmark.judge import ThreeMetricTextJudge
from vis_benchmark.judge import ThreeMetricVisJudge

ROOT = Path(__file__).resolve().parents[1]


def respond(request):
    data = json.loads(request.content)
    last = data["messages"][-1]
    msg = {"role": "assistant", "content": ""}
    if "tools" not in data:
        payload = json.loads(last["content"])
        assert data["temperature"] == 0.0
        assert "Paper Details" in payload["retrieved_evidence"][0]
        if "ACS" in payload["metrics"]:
            (chart,) = payload["charts"]
            assert chart["chart_type"] == "BarChart"
            assert chart["chart_data"] == {"labels": ["A", "B"], "values": [1, 9]}
            assert chart["source"] == "renderer"
            assert len(payload["retrieved_evidence"]) == 1
        else:
            assert "charts" not in payload
        decisions = {
            k: [{"description": r["description"], "pass": True} for r in v["rubrics"]]
            for k, v in payload["metrics"].items()
        }
        msg["content"] = json.dumps({"rubric_pass": decisions})
    elif last["role"] == "user":
        msg["tool_calls"] = [
            {
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "PaperInfo",
                    "arguments": json.dumps({"id": "123"}),
                },
            }
        ]
    elif (
        last.get("tool_call_id") == "call_1"
        and "SSB fixture" in data["messages"][1]["content"]
    ):
        args = {"title": "Comparison", "data": {"labels": ["A", "B"], "values": [1, 9]}}
        msg["tool_calls"] = [
            {
                "type": "function",
                "id": "plot_2",
                "function": {"name": "BarChart", "arguments": json.dumps(args)},
            }
        ]
    else:
        assert last["role"] == "tool"
        assert "SCILENS_CHART_V1" not in last["content"]
        msg["content"] = "<answer>Fixture answer</answer>"
    return httpx.Response(
        200,
        json={
            "id": "test",
            "object": "chat.completion",
            "model": data["model"],
            "created": 1,
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        },
    )


def local_client():
    return OpenAI(
        api_key="EMPTY",
        base_url="http://localhost/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


class PipelineTests(unittest.TestCase):
    def test_tool_dispatch_and_scoring(self):
        from PlotTools import BasePlotTool

        with (
            TemporaryDirectory() as td,
            redirect_stdout(io.StringIO()),
            patch.dict(
                os.environ,
                SUMMARY_API_KEY="EMPTY",
                SUMMARY_API_BASE="http://localhost/v1",
            ),
            patch("pymongo.MongoClient"),
            patch.object(BasePlotTool, "DEFAULT_SAVE_DIR", Path(td)),
        ):

            def create():
                a = Qwen3EvaluatorTool(client=local_client(), seed=seed)
                self.assertEqual(len(a.toolbox.tools), 12)
                info = a.toolbox.tools["PaperInfo"]
                info.papermanager.get_paper_info = lambda *args, **kw: {
                    "title": "Example"
                }
                return a

            for cls in (ThreeMetricTextJudge, ThreeMetricVisJudge):
                directory = Path(td) / cls.task
                directory.mkdir()
                bank = directory / "bank.jsonl"
                case = next(
                    read_cases(
                        ROOT / f"{cls.task}_benchmark" / f"{cls.task}_benchmark.jsonl"
                    )
                )
                case["gold_answer"] = "Reference"
                if cls.task == "vis":
                    case["question"] = "SSB fixture"
                bank.write_text(json.dumps(case) + "\n", encoding="utf-8")
                seeds = [2, 3, 5, 7, 11]
                with local_client() as client:
                    judge = cls(client=client, require_reference=True)
                    for seed in seeds:
                        trajectory = directory / f"{seed}.jsonl"
                        self.assertTrue(run_cases(create, [case], trajectory, 1))
                        row = json.loads(trajectory.read_text())
                        expected = (2, 3) if cls.task == "vis" else (1, 2)
                        self.assertEqual(
                            (row["tool_call_nums"], row["rounds"]), expected
                        )
                        result = judge.process_file(
                            trajectory, bank, directory / f"{seed}.scores.jsonl"
                        )
                        self.assertEqual(result["valid"], 1)
                summary = aggregate(directory, cls.task, bank, seeds)
                self.assertAlmostEqual(
                    summary["scores_on_common_cases"]["overall"]["mean"], 1.0
                )
                self.assertEqual(
                    summary["scores_on_common_cases"]["overall"]["sample_sd"], 0.0
                )
                self.assertFalse(summary["complete"])
