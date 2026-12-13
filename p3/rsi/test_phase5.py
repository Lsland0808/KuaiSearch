"""Run with the same PYTHONPATH as the Phase 5 launcher; no GPU/data required."""

import unittest, tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from engine import baseline, config, read, digest
from gates import decide, paired, pick, holm, utility
from evolve import audit, evolve


class Tests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            dict(
                G=[0.5] * 50,
                W=[3] * 50,
                tokens=[100] * 50,
                ms=[50] * 50,
                R50=[0.2] * 50,
                S=[0.9] * 50,
                ok=[1] * 50,
                empty=[0] * 50,
                turns=[1] * 50,
                relax=[0] * 50,
                parse_diff=[0] * 50,
            )
        )
        self.h = baseline()
        self.conf = config("5_rsi")

    def score(self, h, name):
        self.assertIn(name, ["synthetic", "guard", "evolve"])
        return self.df

    def test_gate(self):
        old = self.df
        for cost, expected in [(100, "eligible"), (200, "cost")]:
            data = old.assign(R50=0.22, tokens=cost)
            ci = paired(data, old, old, 0, 0, 500)
            a, b = [utility(x, old, 0, slice(None)) for x in [old, data]]
            self.assertEqual(
                decide(old, data, a, b, ci, "rrsi", self.conf["gate"]), expected
            )
        self.assertEqual(holm({"a": 0.01, "b": 0.1}), {"a": 0.02, "b": 0.1})
        self.assertIsNone(pick([dict(reason="invalid")]))

    def test_audit(self):
        seen = set()
        for patch, reason in [
            ({"w_bm25": 1}, "invalid"),
            ({"code": "x"}, "invalid"),
            ({"min_keep": 8}, ""),
            ({"min_keep": 8}, "duplicate"),
        ]:
            self.assertEqual(audit(self.h, patch, seen, [], 1), reason)

    def test_early_stop_resume(self):
        plan = dict(
            parent=digest(self.h),
            changes=[{"w_bm25": 0.6}, {"min_keep": 8}, {"rrf_k": 80}],
        )
        with tempfile.TemporaryDirectory() as temp, patch(
            "evolve.propose", return_value=plan
        ) as prop:
            self.root = Path(temp)
            for group in self.conf["groups"]:
                self.assertEqual(evolve(self, group, []), self.h)
                self.assertEqual(len(read(self.root / group / "history.json")), 2)
                self.assertEqual(evolve(self, group, []), self.h)
            self.assertEqual(prop.call_count, len(self.conf["groups"]) * 2)


if __name__ == "__main__":
    unittest.main()
