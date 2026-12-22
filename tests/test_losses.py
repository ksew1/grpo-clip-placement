import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "clip_pilot"))

try:
    import torch

    import losses
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is not installed")
class Losses(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.ratio = torch.exp(torch.randn(2000, dtype=torch.float64))
        self.terms = torch.randn(2000, 3, dtype=torch.float64)
        self.terms[::7] = 0.0

    def test_gap_identity(self):
        for eps in (0.1, 0.2, 0.5):
            gap = losses.joint_term(self.ratio, self.terms, eps) - losses.separate_term(self.ratio, self.terms, eps)
            want = losses.cancelled_mass(self.terms) * losses.clip_distance(self.ratio, eps)
            self.assertTrue(torch.allclose(gap, want, atol=1e-12))
            self.assertTrue((gap >= -1e-12).all())

    def test_equal_at_the_clip_bounds_and_without_conflict(self):
        for value in (0.8, 1.0, 1.2):
            ratio = torch.full((2000,), value, dtype=torch.float64)
            self.assertTrue(torch.allclose(losses.joint_term(ratio, self.terms, 0.2), losses.separate_term(ratio, self.terms, 0.2)))
        same_sign = self.terms.abs()
        self.assertTrue(torch.allclose(losses.joint_term(self.ratio, same_sign, 0.2), losses.separate_term(self.ratio, same_sign, 0.2)))

    def test_equal_gradients_at_ratio_one(self):
        logp = torch.randn(2000, dtype=torch.float64, requires_grad=True)
        grads = []
        for term in (losses.joint_term, losses.separate_term):
            ratio = torch.exp(logp - logp.detach())
            grads.append(torch.autograd.grad(term(ratio, self.terms, 0.2).sum(), logp)[0])
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-12))
        self.assertTrue(torch.allclose(grads[0], self.terms.sum(-1), atol=1e-12))

    def test_gradients_differ_outside_the_clip_with_conflict(self):
        logp = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        old = torch.full((1,), -0.5, dtype=torch.float64)
        terms = torch.tensor([[2.0, -1.0]], dtype=torch.float64)
        ratio = torch.exp(logp - old)
        joint = torch.autograd.grad(losses.joint_term(ratio, terms, 0.2).sum(), logp, retain_graph=True)[0]
        sep = torch.autograd.grad(losses.separate_term(ratio, terms, 0.2).sum(), logp)[0]
        self.assertEqual(joint.item(), 0.0)
        self.assertAlmostEqual(sep.item(), -ratio.item())


if __name__ == "__main__":
    unittest.main()
