import math
import unittest

try:
    import torch

    from training.objectives import categorical_kl, icepop_loss, sft_loss
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install training/requirements.txt for objective tests")
class ObjectiveTests(unittest.TestCase):
    def test_observation_mask(self):
        logp = torch.tensor([[-2.0, -81.0, -4.0], [-1.0, -3.0, -4.0]], requires_grad=True)
        targets = torch.tensor([[True, True, True], [True, False, False]])
        tools = torch.tensor([[False, True, False], [False, False, False]])
        loss = sft_loss(logp, targets, tools)
        self.assertAlmostEqual(loss.item(), 2)
        loss.backward()
        self.assertTrue(torch.equal(logp.grad, torch.tensor([[-0.25, 0, -0.25], [-0.5, 0, 0]])))

    def test_gate_denominator_and_kl(self):
        current = torch.full((1, 2, 3), -2.0, requires_grad=True)
        train = current.detach().clone().requires_grad_()
        infer = torch.tensor([[[-2.0, -4.0, -2.0], [-2.0, -2.0, -2.0]]], requires_grad=True)
        adv = torch.ones_like(current)
        mask = torch.tensor([[[True, True, False], [True, False, False]]])
        kl = torch.full_like(current, 0.5, requires_grad=True)
        loss = icepop_loss(
            current, train, infer, adv, kl, mask, alpha=0.8, beta=1.2, epsilon=0.2, gamma=0.1
        )
        self.assertAlmostEqual(loss.item(), -0.7, places=6)
        loss.backward()
        self.assertTrue(torch.allclose(current.grad, torch.tensor([[[-0.25, 0, 0], [-0.5, 0, 0]]])))
        self.assertAlmostEqual(kl.grad[0, 0, 1].item(), 0.025)
        self.assertIsNone(train.grad)
        self.assertIsNone(infer.grad)

    def test_clipping(self):
        old = torch.full((1, 1, 2), -2.0)
        now = (old + torch.tensor([math.log(1.5), math.log(0.5)])).requires_grad_()
        mask = torch.ones_like(old, dtype=torch.bool)
        loss = icepop_loss(
            now,
            old,
            old,
            torch.tensor([[[1.0, -1.0]]]),
            torch.zeros_like(old),
            mask,
            alpha=0.9,
            beta=1.1,
            epsilon=0.2,
            gamma=0,
        )
        loss.backward()
        self.assertAlmostEqual(loss.item(), -0.2, places=6)
        self.assertEqual(now.grad.abs().sum().item(), 0.0)

    def test_policy_step(self):
        logits = torch.nn.Parameter(torch.zeros(1, 2, 3, 4))
        reference = torch.zeros_like(logits, requires_grad=True)
        opt = torch.optim.SGD([logits], lr=0.1)
        logp = logits.log_softmax(-1)[..., 0]
        loss = icepop_loss(
            logp,
            logp.detach(),
            logp.detach(),
            torch.ones_like(logp),
            categorical_kl(logits, reference),
            torch.ones_like(logp, dtype=torch.bool),
            alpha=0.85,
            beta=1.15,
            epsilon=0.2,
            gamma=0.01,
        )
        loss.backward()
        opt.step()
        self.assertGreater(logits.softmax(-1)[0, 0, 0, 0].item(), 0.25)
        self.assertIsNone(reference.grad)
