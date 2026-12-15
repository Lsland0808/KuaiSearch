import unittest
import torch
import numpy as np
from scale_loss import batches, ranking, choose, guard


class Tests(unittest.TestCase):
    def test_batch(self):
        self.assertEqual(
            [list(map(len, b)) for b in batches(map(range, [512, 512, 2196, 1]))],
            [[512, 512], [2196], [1]],
        )

    def test_rank(self):
        for o in (1, 2, 3):
            y = np.array([1, 0, 1, 1, 0, 0, 0])
            z = torch.tensor([1.0, -1.0, 0.0, 1.0, 2.0, 2.0, 3.0], requires_grad=True)
            v = ranking(z, y, [2, 2, 2, 1], o)
            self.assertLess(v, ranking(-z, y, [2, 2, 2, 1], o))
            v.backward()
            self.assertTrue(z.grad[0] < 0 and z.grad[1] > 0 and not z.grad[2:].any())
            a = torch.randn(2196, requires_grad=True)
            labels = np.arange(2196) % 2
            x = ranking(a, labels, [2196], o, 32)
            torch.testing.assert_close(x, ranking(a, labels, [2196], o, 2200))
            x.backward()
            self.assertTrue(torch.isfinite(a.grad).all())

    def test_weight(self):
        z = torch.tensor([1.0, 0.0])
        v = ranking(z, np.array([1, 0]), [2], 3)
        self.assertAlmostEqual(v.item(), np.log1p(np.exp(-1)) * (1 - 1 / np.log2(3)), 6)

    def test_resume(self):
        guard({"a": 1}, {"a": 1}, True)
        with self.assertRaises(ValueError):
            guard({"a": 1}, {"a": 2}, True)

    def test_select(self):
        d = {
            (f"E{i}", s): dict(
                GAUC=i,
                NDCG10=0.1,
                LogLoss=1,
                seconds=1,
                saturation=0.01 if i == 3 else 0,
            )
            for i in range(6)
            for s in range(2)
        }
        del d["E5", 0]
        self.assertEqual(choose(d, range(2))["index"], 0)
        d["E3", 0]["saturation"] = 0
        self.assertEqual(choose(d, range(2))["index"], 1)


if __name__ == "__main__":
    unittest.main()
