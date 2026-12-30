"""One interaction protocol for the four local evaluation backends."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "evaluation"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmark_judge import read_cases
from evaluation.chart_evidence import visible_output

MAX_ROUNDS = 200
KEEP_LAST = 5
MAX_RETRIES = 5
TEMPERATURE = 0.6
TOP_P = 0.95


def request_seed(run, case, step):
    data = f"{run}/{case}/{step}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big") & 0x7FFFFFFF


class Agent:
    def __init__(
        self,
        url="",
        model=None,
        api_key="EMPTY",
        system_message=None,
        max_tokens=None,
        enable_thinking=True,
        *,
        seed=0,
        client=None,
        toolbox=None,
    ):
        self.system_message = system_message or self.prompt
        self.model = model or os.getenv("VLLM_MODEL_NAME") or self.default_model
        self.max_tokens = max_tokens or int(os.getenv("SCILENS_MAX_TOKENS", "8192"))
        self.enable_thinking = enable_thinking
        self.seed = seed
        self.case_id = 1
        if client is None:
            from openai import OpenAI

            ports = os.getenv("VLLM_PORTS", self.ports).split(",")
            endpoints = [url] if url else [f"http://127.0.0.1:{int(p)}/v1" for p in ports]
            self.clients = [
                OpenAI(base_url=host, api_key=os.getenv("VLLM_API_KEY", api_key))
                for host in endpoints
            ]
        else:
            self.clients = [client]
        if toolbox is None:
            if not (os.getenv("SUMMARY_API_BASE") and os.getenv("SUMMARY_API_KEY")):
                raise RuntimeError(
                    "Set SUMMARY_API_BASE and SUMMARY_API_KEY for the summarization tool"
                )
            from ResearchToolBox import ResearchToolbox

            toolbox = ResearchToolbox()
        self.toolbox = toolbox
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "EmbeddingSearch",
                    "description": "Semantic search using vector embeddings. Input detailed natural language query.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "KeywordSearch",
                    "description": "Coarse-grained search. Input 1-3 general domain keywords ONLY.",
                    "parameters": {
                        "type": "object",
                        "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
                        "required": ["keywords"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ReferenceSearch",
                    "description": "Find outgoing citations (papers cited by this paper).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "description": "Unique paper ID"},
                            "title": {"type": "string", "description": "Exact title"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "PaperInfo",
                    "description": "Retrieve full metadata (Abstract, Authors, Venue) by ID or exact title.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "description": "Unique paper ID"},
                            "title": {"type": "string", "description": "Exact title"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ShortestPath",
                    "description": "Find shortest citation path between two papers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "start_id": {"type": "string"},
                            "end_id": {"type": "string"},
                            "start_title": {"type": "string"},
                            "end_title": {"type": "string"},
                            "max_depth": {"type": "integer", "default": 3},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "GetKhop",
                    "description": "Retrieve K-hop citation network.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "title": {"type": "string"},
                            "k": {"type": "integer", "default": 2},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "GetInDegree",
                    "description": "Find papers that cite this paper (Incoming citations).",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}, "title": {"type": "string"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Summarize",
                    "description": "Summarize text.",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                        "required": ["content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "LineChart",
                    "description": "Create line chart for trend visualization (e.g., citation trends over years).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "description": "Chart title"},
                            "x_label": {"type": "string", "description": "X-axis label"},
                            "y_label": {"type": "string", "description": "Y-axis label"},
                            "data": {
                                "type": "object",
                                "properties": {
                                    "labels": {
                                        "type": "array",
                                        "items": {"type": ["integer", "string"]},
                                        "description": "X-axis values",
                                    },
                                    "datasets": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "label": {"type": "string"},
                                                "values": {
                                                    "type": "array",
                                                    "items": {"type": "number"},
                                                },
                                            },
                                            "required": ["label", "values"],
                                        },
                                    },
                                },
                                "required": ["labels", "datasets"],
                            },
                        },
                        "required": ["title", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "BarChart",
                    "description": "Create bar chart for comparing categories (e.g., Top N papers).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "x_label": {"type": "string"},
                            "y_label": {"type": "string"},
                            "data": {
                                "type": "object",
                                "properties": {
                                    "labels": {"type": "array", "items": {"type": "string"}},
                                    "values": {"type": "array", "items": {"type": "number"}},
                                },
                                "required": ["labels", "values"],
                            },
                            "orientation": {
                                "type": "string",
                                "enum": ["vertical", "horizontal"],
                                "default": "vertical",
                            },
                        },
                        "required": ["title", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "PieChart",
                    "description": "Create pie chart for showing proportions (e.g., field distribution).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "data": {
                                "type": "object",
                                "properties": {
                                    "labels": {"type": "array", "items": {"type": "string"}},
                                    "values": {"type": "array", "items": {"type": "number"}},
                                },
                                "required": ["labels", "values"],
                            },
                        },
                        "required": ["title", "data"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ScatterPlot",
                    "description": "Create scatter plot for correlation analysis (e.g., citations vs year).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "x_label": {"type": "string"},
                            "y_label": {"type": "string"},
                            "data": {
                                "type": "object",
                                "properties": {
                                    "points": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "x": {"type": "number"},
                                                "y": {"type": "number"},
                                                "label": {"type": "string"},
                                            },
                                            "required": ["x", "y"],
                                        },
                                    }
                                },
                                "required": ["points"],
                            },
                        },
                        "required": ["title", "data"],
                    },
                },
            },
        ]

        self.names = {entry["function"]["name"] for entry in self.tools}
        missing = self.names.difference(self.toolbox.tools)
        if missing:
            raise RuntimeError(f"Missing tools: {sorted(missing)}")
        self.loop = asyncio.new_event_loop()

    def close(self):
        if not self.loop.is_closed():
            for tool in self.toolbox.tools.values():
                for attr in ("faiss_client", "client"):
                    obj = getattr(tool, attr, None)
                    if obj is not None and inspect.iscoroutinefunction(getattr(obj, "close", None)):
                        self.loop.run_until_complete(obj.close())
                for client in getattr(tool, "clients", []):
                    client.close()
                mongo = getattr(tool, "mongo_client", None)
                if mongo is not None:
                    mongo.close()
                papers = getattr(tool, "papermanager", None)
                if papers is not None:
                    papers.client.close()
            self.loop.close()
        for client in self.clients:
            if hasattr(client, "close"):
                client.close()

    def _get_pruned_messages(
        self, messages: list[dict[str, Any]], keep_last: int = 5
    ) -> list[dict[str, Any]]:
        pruned_messages = copy.deepcopy(messages)

        tool_indices = [i for i, msg in enumerate(pruned_messages) if msg.get("role") == "tool"]

        for idx in tool_indices:
            msg = pruned_messages[idx]
            msg["content"] = visible_output(msg.get("content"))

        if len(tool_indices) <= keep_last:
            return pruned_messages

        cutoff_count = len(tool_indices) - keep_last
        indices_to_prune = tool_indices[:cutoff_count]

        for idx in indices_to_prune:
            pruned_messages[idx]["content"] = ""

        return pruned_messages

    def _run_toolbox_sync(self, tool_name: str, tool_args: dict):
        from openai_harmony import Author, Role, TextContent
        from openai_harmony import Message as HarmonyMessage

        if not self.toolbox:
            return "Error: ResearchToolbox not initialized."

        async def run():
            payload = {"tool_name": tool_name, "tool_args": tool_args}
            payload_json = json.dumps(payload, ensure_ascii=False)

            msg = HarmonyMessage(
                author=Author(role=Role.ASSISTANT, name="assistant"),
                content=[TextContent(text=payload_json)],
            )

            full_response = ""
            try:
                async for chunk in self.toolbox._process(msg):
                    if chunk.content and hasattr(chunk.content[0], "text"):
                        full_response += chunk.content[0].text
                    else:
                        full_response += str(chunk)
            except Exception as e:
                full_response = f"Toolbox Runtime Error: {e}"

            return full_response

        try:
            return self.loop.run_until_complete(run())
        except Exception as e:
            return f"Async Execution Error: {str(e)}"

    def _call_response_api(self, messages):
        client = self.clients[(self.case_id - 1) % len(self.clients)]
        response = client.chat.completions.create(
            model=self.model,
            tools=self.tools,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            seed=request_seed(self.seed, self.case_id, self.stats["rounds"]),
        )
        msg = response.choices[0].message
        result = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
        thinking = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if thinking:
            result["reasoning_content"] = thinking
        return result

    def parse_calls(self, msg):
        content = msg.get("content") or ""
        if content.count("<think>") != content.count("</think>"):
            raise ValueError("Unclosed thinking tag")
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        calls = msg.get("tool_calls") or []
        if not calls and "<tool_call>" in content:
            blocks = re.findall(r"<tool_call>(.*?)</tool_call>", content, re.S)
            if len(blocks) != content.count("<tool_call>") or len(blocks) != content.count(
                "</tool_call>"
            ):
                raise ValueError("Unclosed tool tag")
            for block in blocks:
                name, sep, raw = block.partition("{")
                if not sep:
                    raise ValueError("Missing tool JSON")
                obj = json.loads(sep + raw)
                if name.strip():
                    obj = {"name": name.strip(), "arguments": obj}
                calls.append({"type": "function", "function": obj})
            content = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.S).strip()
        if not calls and "</tool_call>" in content:
            raise ValueError("Unmatched tool tag")
        parsed = []
        for i, call in enumerate(calls):
            f = call["function"]
            name = f["name"]
            args = f["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if name not in self.names or not isinstance(args, dict):
                raise ValueError("Unknown tool or malformed arguments")
            call["id"] = call.get("id") or f"call_{self.stats['rounds']}_{i}"
            f["arguments"] = json.dumps(args, ensure_ascii=False)
            parsed.append((call["id"], name, args))
        if calls:
            msg["tool_calls"] = calls
        if parsed and "<answer>" in content:
            raise ValueError("Emit either tool calls or an answer")
        if not parsed:
            match = re.search(r"<answer>(.*?)</answer>\s*$", content, re.S)
            if (
                not match
                or not match[1].strip()
                or content.count("<answer>") != 1
                or content.count("</answer>") != 1
            ):
                raise ValueError("Provide a nonempty final answer in matching <answer> tags")
        return parsed

    def get_resp(self, message_list, top_p=-1, temperature=-1):
        if self.system_message and not any(m["role"] == "system" for m in message_list):
            message_list.insert(0, {"role": "system", "content": self.system_message})
        self.stats = {
            "rounds": 0,
            "tool_call_nums": 0,
            "format_retries": 0,
            "termination": "inference_error",
        }
        rejected = 0
        for turn in range(1, MAX_ROUNDS + 1):
            self.stats["rounds"] = turn
            prompt = self._get_pruned_messages(message_list, keep_last=KEEP_LAST)
            msg = self._call_response_api(prompt)
            try:
                calls = self.parse_calls(msg)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                if rejected >= MAX_RETRIES:
                    self.stats["termination"] = "format_limit"
                    return "", message_list
                rejected += 1
                self.stats["format_retries"] += 1
                # Missing terminal tags are rerolled. Invalid tool syntax receives feedback.
                if msg.get("tool_calls") or "<tool_call>" in (msg.get("content") or ""):
                    message_list.append(
                        {
                            "role": "user",
                            "content": f"Invalid tool format ({exc}). Retry with a valid JSON tool call.",
                        }
                    )
                continue
            rejected = 0
            message_list.append(msg)
            if not calls:
                self.stats["termination"] = "answer"
                return msg["content"].strip(), message_list
            for call_id, name, args in calls:
                self.stats["tool_call_nums"] += 1
                result = self._run_toolbox_sync(name, args)
                message_list.append(
                    {"role": "tool", "tool_call_id": call_id, "content": str(result)}
                )
        self.stats["termination"] = "round_limit"
        return "", message_list

    def __call__(self, message_list, **kwargs):
        return self.get_resp(message_list, **kwargs)


def evaluate(agent, case):
    agent.case_id = case["case_id"]
    messages = [{"role": "user", "content": case["question"]}]
    error = None
    try:
        answer, messages = agent(messages)
    except Exception as exc:
        answer = ""
        error = type(exc).__name__
    return {
        "case_id": case["case_id"],
        "question": case["question"],
        "gold_answer": case["gold_answer"],
        "model_answer": answer,
        "model": agent.model,
        "seed": agent.seed,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": agent.max_tokens,
        **agent.stats,
        "status": "success" if answer else "failed",
        "error": error or (None if answer else agent.stats["termination"]),
        "conversations": messages,
    }


def run_cases(factory, cases, output, workers):
    """Assign IDs before dispatch. Write every result once, in input order."""
    local = threading.local()
    agents = []

    def worker(case):
        if not hasattr(local, "agent"):
            local.agent = factory()
            agents.append(local.agent)
        return evaluate(local.agent, case)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = failed = 0
    try:
        with out.open("x", encoding="utf-8") as sink, ThreadPoolExecutor(workers) as pool:
            for row in pool.map(worker, cases):
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += 1
                failed += row["status"] != "success"
    finally:
        for agent in agents:
            agent.close()
    print(json.dumps({"total": total, "failed": failed, "successful": total - failed}))
    return total > 0 and failed == 0


def cli(cls):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "eval"], default="single")
    parser.add_argument("--qa_path", type=Path)
    parser.add_argument("--out_path", type=Path, default=Path("results.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--enable_thinking", action="store_true", default=True)
    parser.add_argument("--question", default="Find the original BERT paper and cite its authors.")
    args = parser.parse_args()

    def factory():
        return cls(seed=args.seed, url=os.getenv("VLLM_BASE_URL", ""))

    if args.mode == "single":
        agent = factory()
        try:
            print(
                json.dumps(
                    evaluate(agent, {"case_id": 1, "question": args.question, "gold_answer": ""}),
                    ensure_ascii=False,
                )
            )
        finally:
            agent.close()
    elif not args.qa_path or args.workers < 1:
        parser.error("Provide --qa_path and a positive --workers")
    elif not run_cases(factory, list(read_cases(args.qa_path)), args.out_path, args.workers):
        raise SystemExit(2)
