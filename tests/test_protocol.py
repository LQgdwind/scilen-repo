import asyncio
import importlib.util
import io
import json
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmark_judge import TASKS, read_cases, score, validate_metrics
from data_filter import correctness_filter as verify
from evaluation import benchmark
from evaluation.local_agent import evaluate, request_seed, run_cases
from evaluation.qwen3_eval import Qwen3EvaluatorTool
from KG_construct.subgraph_sample import build, walk

ROOT = Path(__file__).resolve().parents[1]


def reply(metrics, flag=True):
    return json.dumps(
        {
            "rubric_pass": {
                k: [{"description": row["description"], "pass": flag} for row in m["rubrics"]]
                for k, m in metrics.items()
            }
        }
    )


def response(content="", calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


class JudgeTests(unittest.TestCase):
    def test_bank(self):
        for task, expected_missing in (("text", [14, 339, 417]), ("vis", [378])):
            cases = list(read_cases(ROOT / f"{task}_benchmark" / f"{task}_benchmark.jsonl"))
            self.assertEqual(len(cases), 500)
            absent = []
            client = Mock()
            judge = benchmark.JUDGES[task](client=client)
            for row in cases:
                cfg = row["metrics"]
                if not cfg:
                    absent.append(row["case_id"])
                    sample = {"question": row["question"], "model_answer": "fixture"}
                    _, result, valid = judge._process_item(
                        (0, json.dumps(sample)), {row["question"]: cfg}
                    )
                    self.assertFalse(valid)
                    self.assertIsNone(result["judge_scores"]["overall_score"])
                    continue
                validate_metrics(task, cfg)
                self.assertAlmostEqual(score(cfg, reply(cfg))["overall_score"], 1)
                self.assertEqual(score(cfg, reply(cfg, False))["overall_score"], 0)
                with self.assertRaises(ValueError):
                    score(cfg, reply(cfg, "false"))
                with self.assertRaises(ValueError):
                    score(cfg, reply({"unknown": next(iter(cfg.values()))}))
            self.assertEqual(absent, expected_missing)
            client.chat.completions.create.assert_not_called()

    def test_retry_and_prompt(self):
        for task, cls in benchmark.JUDGES.items():
            m = next(read_cases(ROOT / f"{task}_benchmark" / f"{task}_benchmark.jsonl"))["metrics"]
            client = Mock()
            client.chat.completions.create.side_effect = [
                response("invalid"),
                response(reply(m, "false")),
                response(reply(m, False)),
            ]
            judge = cls(client=client)
            item = {
                "question": "q",
                "gold_answer": "gold",
                "model_answer": "answer",
                "conversations": [{"role": "tool", "content": "retrieved"}],
            }
            _, result, ok = judge._process_item((0, json.dumps(item)), {"q": m})
            self.assertTrue(ok)
            self.assertEqual(result["judge_scores"]["overall_score"], 0)
            calls = client.chat.completions.create.call_args_list
            self.assertEqual([call.kwargs["temperature"] for call in calls], [0.0] * 3)
            messages = calls[0].kwargs["messages"]
            self.assertIn("retrieved", messages[1]["content"])
            self.assertIn("gold", messages[1]["content"])
            for k in TASKS[task]:
                self.assertIn(k, messages[0]["content"])
            for k in TASKS["vis" if task == "text" else "text"]:
                self.assertNotIn(k, messages[0]["content"])
            client.chat.completions.create.side_effect = None
            client.chat.completions.create.return_value = response(reply(m, "false"))
            _, bad, ok = judge._process_item((0, json.dumps(item)), {"q": m})
            self.assertFalse(ok)
            self.assertIsNone(bad["judge_scores"]["overall_score"])

    def test_five_runs(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            task = "text"
            bank = out / "bank.jsonl"
            obj = next(read_cases(ROOT / "text_benchmark/text_benchmark.jsonl"))
            cfg = obj["metrics"]
            bank.write_text(
                json.dumps({"question": "bad", "metrics": {}})
                + "\n"
                + json.dumps({"question": "good", "metrics": cfg, "answer": "a"})
                + "\n"
            )
            seeds = [51, 52, 53, 54, 55]
            for s in seeds:
                client = Mock()
                client.chat.completions.create.return_value = response(reply(cfg, s < 54))
                judge = benchmark.JUDGES[task](client=client)
                traj = out / f"{s}.jsonl"
                traj.write_text(
                    "".join(
                        json.dumps(
                            dict(
                                row,
                                model_answer="x",
                                seed=s,
                                model="test",
                                max_tokens=128,
                                top_p=0.95,
                                temperature=0.6,
                            )
                        )
                        + "\n"
                        for row in read_cases(bank)
                    )
                )
                summary = judge.process_file(traj, bank, out / f"{s}.scores.jsonl")
                self.assertEqual(summary["valid"], 1)
                self.assertEqual(summary["invalid"], {"missing_or_invalid_metrics": 1})
            report = benchmark.aggregate(out, task, bank, seeds)
            self.assertFalse(report["complete"])
            self.assertEqual(report["excluded_case_ids"], [1])
            stats = report["scores_on_common_cases"]["overall"]
            self.assertAlmostEqual(stats["mean"], 0.6)
            self.assertAlmostEqual(stats["sample_sd"], 0.3**0.5)
            with self.assertRaises(ValueError):
                benchmark.aggregate(out, task, bank, [51] * 5)


def make_agent(cls=Qwen3EvaluatorTool):
    names = {
        "EmbeddingSearch",
        "KeywordSearch",
        "PaperInfo",
        "ReferenceSearch",
        "GetKhop",
        "GetInDegree",
        "ShortestPath",
        "Summarize",
        "LineChart",
        "BarChart",
        "PieChart",
        "ScatterPlot",
    }
    client = Mock()
    agent = cls(client=client, toolbox=NS(tools=dict.fromkeys(names)), seed=31)
    agent._run_toolbox_sync = Mock(return_value="paper")
    return agent


class AgentTests(unittest.TestCase):
    def test_all_models(self):
        for filename in benchmark.AGENTS.values():
            spec = importlib.util.spec_from_file_location(
                "evaluation.backend", ROOT / "evaluation" / filename
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            a = make_agent(module.Qwen3EvaluatorTool)
            self.addCleanup(a.close)
            create = a.clients[0].chat.completions.create
            create.return_value = response(
                '<tool_call>{"name":"PaperInfo","arguments":{"id":"x"}}</tool_call>'
            )
            row = evaluate(a, {"case_id": 17, "question": "q", "gold_answer": "g"})
            self.assertEqual(row["termination"], "round_limit")
            self.assertEqual(row["tool_call_nums"], 200)
            self.assertEqual(row["status"], "failed")
            self.assertEqual(create.call_count, 200)
            self.assertEqual(len(row["conversations"]), 402)
            last = create.call_args.kwargs
            self.assertEqual(last["temperature"], 0.6)
            self.assertEqual(last["top_p"], 0.95)
            self.assertEqual(last["seed"], request_seed(31, 17, 200))
            self.assertEqual(
                len([m for m in last["messages"] if m["role"] == "tool" and m["content"]]), 5
            )
            self.assertNotEqual(request_seed(31, 17, 200), request_seed(32, 17, 200))
            self.assertEqual(
                sum(m["role"] == "tool" and bool(m["content"]) for m in row["conversations"]), 200
            )

    def test_missing_tag_and_multiple_calls(self):
        a = make_agent()
        self.addCleanup(a.close)
        create = a.clients[0].chat.completions.create
        create.side_effect = [
            response("<answer>partial"),
            response("<tool_call>broken</tool_call>"),
            response('<tool_call>PaperInfo {"id": 1}</tool_call>' * 2),
            response("<answer>done</answer>"),
        ]
        row = evaluate(a, {"case_id": 1, "question": "q", "gold_answer": ""})
        self.assertEqual((row["rounds"], row["tool_call_nums"], row["format_retries"]), (4, 2, 2))
        self.assertEqual(row["status"], "success")
        create.side_effect = None
        create.return_value = response("<answer>partial")
        row = evaluate(a, {"case_id": 1, "question": "q", "gold_answer": ""})
        self.assertEqual(row["termination"], "format_limit")
        self.assertEqual(row["model_answer"], "")

    def test_ids_across_workers(self):
        def factory():
            a = make_agent()
            a.clients[0].chat.completions.create.return_value = response("<answer>yes</answer>")
            return a

        with TemporaryDirectory() as td, redirect_stdout(io.StringIO()):
            path = Path(td) / "results.jsonl"
            cases = [{"case_id": i, "question": str(i), "gold_answer": "a"} for i in range(1, 501)]
            self.assertTrue(run_cases(factory, cases, path, 4))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["case_id"] for r in rows], list(range(1, 501)))


class DataTests(unittest.TestCase):
    def test_verifiers(self):
        self.assertEqual(len(set(verify.MODELS)), 20)
        for _ in range(20):
            self.assertEqual(len(set(verify.sample_verifiers())), 4)

        async def vote(negative):
            seen = []

            async def fake(model, q, a):
                seen.append(model)
                return {
                    "model": model,
                    "is_correct": True,
                    "is_unique": not negative or len(seen) != 2,
                }

            with patch.object(verify, "run_agent_verify", fake), patch.object(verify, "log_debug"):
                item = await verify.process_single_qa(
                    {"question": "q", "answer": "a"}, asyncio.Semaphore(1)
                )
                self.assertEqual(len(set(seen)), 4)
                return item

        self.assertIsNone(asyncio.run(vote(True)))
        self.assertEqual(asyncio.run(vote(False))["verification"]["score"], "4/4")

    def test_walk(self):
        history = []

        def neighbors(n):
            history.append(n)
            return [("b" if n == "a" else "a", [("a", "b")])]

        nodes, edges = walk("b", neighbors, random.Random(7))
        self.assertEqual((len(history), nodes, edges), (300, {"a", "b"}, {("a", "b")}))
        self.assertEqual(history[::30], ["b"] * 10)

    def test_splits(self):
        with TemporaryDirectory() as td:
            d = Path(td)
            (d / "paper_summary.jsonl").write_text(
                "".join(json.dumps({"id": i, "title": str(i)}) + "\n" for i in range(1, 21))
            )
            (d / "citation_triples.txt").write_text(
                "".join(f"{i}\tcites\t{i + 1}\n" for i in range(1, 21, 2))
            )
            counts = {"test": 2, "validation": 2, "train": 3}
            build(d, d / "out", counts, 31)
            seen = set()
            for name, n in counts.items():
                rows = list(map(json.loads, (d / "out" / f"{name}.jsonl").read_text().splitlines()))
                self.assertEqual(len(rows), n)
                self.assertEqual(len({r["subgraph_id"] for r in rows}), n)
                papers = set().union(*(set(row["entities"]) for row in rows))
                self.assertTrue(seen.isdisjoint(papers))
                seen.update(papers)
