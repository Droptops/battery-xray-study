"""Optional CPU tests for the actual model components using synthetic inputs."""
import unittest
import torch

from . import dense, review
from .consensus import fuse


class ComponentTests(unittest.TestCase):
    def test_head_loss_and_decode(self):
        torch.manual_seed(7)
        head = dense.Head(8).eval()
        features = torch.randn(2, dense.GRID, dense.GRID, 8)
        raw = head(features)
        target = dense.targets([[], [[10, 20, 100, 140]]])
        value = dense.loss(raw, target)
        self.assertTrue(torch.isfinite(value).all())
        value.backward()
        boxes = dense.decode(raw.detach())
        self.assertEqual(tuple(boxes.shape), (2, 128, 5))
        self.assertTrue(torch.isfinite(boxes).all())

    def test_fusion(self):
        x = [[10, 10, 20, 20, 0.8]]
        y = [[11, 10, 21, 20, 0.7]]
        self.assertEqual(fuse([x, y]), fuse([y, x]))
        self.assertEqual(len(fuse([x, y])), 1)
        self.assertEqual(fuse([[], []]), [])

    def test_second_pass_only_in_band(self):
        x = [[10, 10, 20, 20, 0.85]]
        called = []
        def second():
            called.append(True)
            return x
        self.assertEqual(review.select([], second), (False, []))
        self.assertEqual(review.select([[1, 1, 2, 2, 1.0]], second)[0], False)
        routed, result = review.select(x, second)
        self.assertTrue(routed)
        self.assertEqual((len(called), len(result)), (1, 1))
        self.assertEqual(review.baseline(x), x)


if __name__ == "__main__":
    unittest.main()
