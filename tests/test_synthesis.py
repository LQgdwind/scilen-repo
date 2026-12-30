import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock

from data_synthesis import gen_qa_from_subgraphs, gen_vis_qa


class SynthesisTests(unittest.TestCase):
    def make_agent(self, module):
        graph = SimpleNamespace(entities={"1": {}, "2": {}}, edges=[1])
        agent = module.PaperKGAsearchAgent(graph, max_turns=1)
        agent.construct_base_qa = Mock(
            return_value={
                "question": "base",
                "answer": "answer",
                "statement": "first",
                "_root_pid": "1",
                "_used_edges": [],
                "chart_type": "LineChart",
                "chart_data": {},
            }
        )
        agent.construct_link_qa = Mock(
            return_value={"statement": "second", "_used_edges": [], "_candidate_ids": ["2"]}
        )
        agent.compose_qa = Mock(return_value={"question": "composed", "note": "one hop"})
        agent.direct_generate = Mock(return_value=["attempt"] * 4)
        agent.check_qa_valid = Mock(return_value=True)
        agent.judge_answers = Mock(return_value=[False] * 4)
        return agent

    def test_composition(self):
        for module in (gen_qa_from_subgraphs, gen_vis_qa):
            agent = self.make_agent(module)
            with redirect_stdout(io.StringIO()):
                memory = agent.run()
            self.assertEqual(memory.used_entities, ["1", "2"])
            self.assertEqual(memory.qa["answer"], "answer")
            self.assertEqual(memory.qa["question"], "composed")
            self.assertEqual(memory.qa_history[-1]["direct_gen_acc"], "0/4")

    def test_reject_invalid_or_incomplete_checks(self):
        for module in (gen_qa_from_subgraphs, gen_vis_qa):
            agent = self.make_agent(module)
            agent.check_qa_valid.return_value = False
            self.assertIsNone(agent.run())
            agent.direct_generate.assert_not_called()
            agent.check_qa_valid.return_value = True
            agent.direct_generate.return_value = [None] * 4
            self.assertIsNone(agent.run())
            agent.judge_answers.assert_not_called()
            agent.direct_generate.return_value = ["answer"] * 4
            agent.judge_answers.return_value = [True, False, False, False]
            self.assertIsNone(agent.run())
