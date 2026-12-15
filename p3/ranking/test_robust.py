import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from robust_features import select, pick, Features, BOUNDED, saturation
from paired_metrics import evaluate, bootstrap


class Tests(unittest.TestCase):
    def test_auc(self):
        y = np.array([1] * 47 + [0] * 13, dtype=np.int8)
        f = pd.DataFrame(
            dict(
                session_id=1, is_clicked=y, is_purchased=y, target_item_id=np.arange(60)
            )
        )
        score = np.arange(60) % 7
        m, a = evaluate(f, score, score, raw=True)
        self.assertAlmostEqual(m["GAUC"], roc_auc_score(y, score))
        self.assertAlmostEqual(m["CTCVR_GAUC"], m["GAUC"])
        self.assertEqual(bootstrap({"primary": (a, a)}, 100)["primary"]["delta"], 0)

    def test_select(self):
        f = pd.DataFrame(
            [
                dict(variant=v, rate=r, loss=v, auc=0.5, sat=0.01 if v == 2 else 0.009)
                for v in range(2, 7)
                for r in [0, 0.1, 0.2, 0.3, 0.5]
            ]
        )
        self.assertEqual(select(f)["winner"], 3)
        self.assertFalse(select(f.assign(sat=0.01))["sufficient"])
        self.assertEqual(saturation(np.array([0.0, 0.5, 1.0])), 2 / 3)

    def test_mask(self):
        cols = ["log_item_imp", "item_hist_ctr", "log_price", "budget_delta"] + BOUNDED
        raw = {c: np.zeros(20) for c in cols}
        raw["item"] = np.arange(20) // 2
        policy = Features(
            dict(all_dense_cols=cols, all_sparse_cols=["hard_price_state_id"]),
            {"train": raw},
            dict(unknown=2, **{k: (0, 1) for k in cols}),
        )
        z = dict(dense=np.ones((20, len(cols))) * 100, sparse=np.ones((20, 1)))
        a = policy.apply(z, "train", 6, 0.2)
        self.assertEqual(a["dense"][:, 4].sum(), 4)
        self.assertTrue((a["dense"][::2] == a["dense"][1::2]).all())
        self.assertTrue((a["sparse"][:, 0] == 1 + a["dense"][:, 4]).all())
        self.assertLessEqual(abs(a["dense"]).max(), 5)
        self.assertEqual(z["dense"].max(), 100)

    def test_sampling(self):
        x = pd.DataFrame(
            dict(n=[10] * 10, query_complexity=["a", "b"] * 5, user_activity="x")
        )
        self.assertEqual(pick(x, 35).n.sum(), 40)
        self.assertEqual(pick(x, 35).query_complexity.nunique(), 2)


if __name__ == "__main__":
    unittest.main()
