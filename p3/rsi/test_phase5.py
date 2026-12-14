"""Run with the same PYTHONPATH as the Phase 5 launcher; no GPU/data required."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import splits
from evolve import RULES, audit, build_plan, evolve, fields_for
from gates import decide, holm, paired, pick, utility
from rsi_common import baseline, check_access, config, digest, prompts, read, save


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
        for edit, reason in [
            ({"w_bm25": 1}, "invalid"),
            ({"code": "x"}, "invalid"),
            ({"min_keep": 8}, ""),
            ({"min_keep": 8}, "duplicate"),
        ]:
            self.assertEqual(audit(self.h, edit, seen, [], 1), reason)

    def generate(self, *args):
        self.last_prompt = args[1][0][0]["content"]
        return [["[[0],[0],[0]]"]]

    def test_grid(self):
        self.assertEqual(
            [
                len(RULES[k])
                for k in [
                    "w_bm25",
                    "rrf_k",
                    "max_turns",
                    "early_stop_min_strict",
                    "min_keep",
                    "relax_price_ratio",
                ]
            ],
            [11, 9, 3, 8, 10, 9],
        )
        for k in ["intent", "planning"]:
            self.assertGreaterEqual(len(set(RULES[k])), 25)
        for k, values in RULES.items():
            for v in values:
                self.assertLessEqual(max(map(len, prompts({**self.h, k: v}))), 900)
        self.assertEqual(
            audit(self.h, {"rrf_k": 80}, set(), [], 1, "prompt_only"), "invalid"
        )
        self.assertEqual(
            audit(self.h, {"rrf_k": 80, "min_keep": 3}, set(), [], 7), "invalid"
        )

    def test_refill_and_history(self):
        history = [
            dict(
                trials=[
                    dict(
                        changes={"min_keep": 8},
                        child=digest(dict(self.h, min_keep=8)),
                        reason="SECRET",
                    )
                ]
            )
        ]
        for group in self.conf["groups"]:
            plan = build_plan(self, group, 1, self.h, {}, history, [])
            self.assertEqual(
                "SECRET" in self.last_prompt, group not in ("no_history", "naive")
            )
            self.assertEqual(len(plan["choices"]), 5)
            self.assertEqual(len(plan["rejected"]), 2)
            self.assertEqual(len({r["child"] for r in plan["choices"]}), 5)
            self.assertTrue(
                all(
                    set(r["changes"]) <= set(fields_for(group)) for r in plan["choices"]
                )
            )
        with patch.object(self, "generate", return_value=[["invalid"]]):
            self.assertEqual(
                len(build_plan(self, "rrsi", 1, self.h, {}, [], [])["choices"]), 5
            )

    def test_early_stop_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            self.root = Path(temp)
            for group in self.conf["groups"]:
                self.assertEqual(evolve(self, group, []), self.h)
                p = self.root / group
                hist = read(p / "history.json")
                self.assertEqual(len(hist), 6)
                self.assertEqual(read(p / "coverage.json")["unique"], 30)
                save(p / "history.json", hist[:-1])
                with patch.object(self, "generate", side_effect=AssertionError):
                    self.assertEqual(evolve(self, group, []), self.h)
                self.assertEqual(read(p / "history.json"), hist)

    def test_accept_resets_patience_and_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            self.root = Path(temp)
            import evolve as module

            original = module.pick

            def select(rows):
                t = read(self.root / "status.json")["round"]
                return rows[0] if t in (5, 10) else original(rows)

            with patch("evolve.pick", side_effect=select):
                evolve(self, "rrsi", [])
            hist = read(self.root / "rrsi/history.json")
            self.assertEqual(len(hist), 12)
            self.assertEqual(sum(x["accepted"] for x in hist), 2)
            self.assertEqual(read(self.root / "rrsi/coverage.json")["unique"], 60)

    def test_exhaustion_and_parent_identity(self):
        seen = {digest(self.h)}
        edit = {"rrf_k": 80}
        self.assertEqual(audit(self.h, edit, seen, [], 1), "")
        self.assertEqual(audit(dict(self.h, min_keep=3), edit, seen, [], 2), "")
        self.assertEqual(
            audit(dict(self.h, min_keep=3), {"min_keep": 5}, seen, [], 2), "duplicate"
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(RULES, {"intent": ["", "新规则"], "planning": [""]}),
        ):
            self.root = Path(temp)
            evolve(self, "prompt_only", [])
            summary = read(self.root / "prompt_only/coverage.json")
            self.assertEqual(summary["stop"], "exhausted")
            self.assertEqual(summary["evaluated"], 1)
            self.assertEqual(len(read(self.root / "prompt_only/history.json")), 1)

    def test_split_permissions(self):
        for group in self.conf["groups"]:
            with (
                tempfile.TemporaryDirectory() as temp,
                patch.object(self, "score", wraps=self.score) as scorer,
            ):
                self.root = Path(temp)
                self.conf["rounds"] = 1
                evolve(self, group, [])
                selected = "evolve" if group in ("naive", "no_guard") else "guard"
                self.assertEqual(
                    {
                        call.args[1]
                        for call in scorer.call_args_list
                        if call.args[0] != self.h
                    },
                    {selected},
                )

    def test_splits(self):

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(splits, "DATA", Path(temp)),
        ):
            d = Path(temp)
            ids = np.arange(4500)
            df = pd.DataFrame(
                dict(
                    user_id=ids,
                    session_id=ids + 10000,
                    split="train",
                    query="商品",
                    query_complexity=np.where(ids % 2, "simple", "complex"),
                    clicked_item_ids=[[1]] * len(ids),
                    purchased_item_ids=[[2]] * len(ids),
                )
            )
            df.to_parquet(d / "recall_clean.parquet")
            rank = df[["user_id", "session_id", "split"]].assign(
                user_activity=ids % 3, time_index=0, target_item_id=1, is_clicked=0
            )
            pd.concat([rank, rank.assign(is_clicked=1, time_index=1)]).to_parquet(
                d / "rank_clean.parquet", index=False
            )
            df.iloc[:10].to_parquet(d / "agent_subset_train.parquet")
            df.iloc[10:20].to_parquet(d / "agent_subset_test_sessions.parquet")
            pd.DataFrame(
                dict(
                    item_id=[1],
                    price_median_yuan=[10],
                    brand_name=["品牌"],
                    category_level3_name=["品类"],
                )
            ).to_parquet(d / "items_enriched.parquet")
            cfg = dict(self.conf, v1_splits=str(d / "v1"))
            splits.split(d / "smoke", cfg, True)
            splits.verify_splits(d / "smoke", cfg, True)
            splits.split(
                d / "v1",
                dict(cfg, smoke_sizes=dict(guard=500, evolve=600, synthetic=200)),
                True,
            )
            splits.split(d / "v2", cfg)
            splits.verify_splits(d / "v2", cfg)
            audit = read(d / "v2/audit.json")
            self.assertFalse(any(audit["intersections"].values()))
            self.assertEqual(audit["guard"]["n"], 3000)
            for name in ["evolve", "synthetic"]:
                self.assertEqual(
                    audit[name]["ids"], read(d / "v1/audit.json")[name]["ids"]
                )
            (d / "v2/guard.parquet").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                splits.verify_splits(d / "v2", cfg)
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                splits.split(
                    d / "short",
                    dict(cfg, split_sizes=dict(cfg["split_sizes"], guard=4000)),
                )

    def test_holdout_cache_reads_require_lock(self):
        # Exercise the real cache entry points without loading CUDA or model packages.
        dependencies = [
            "extract_intent_features",
            "run_agentic_search",
            "train_collab_ranking",
            "bootstrap_and_slices",
            "tools",
            "transformers",
            "torch",
        ]
        with (
            patch.dict(sys.modules, {k: MagicMock() for k in dependencies}),
            tempfile.TemporaryDirectory() as temp,
        ):
            from engine import Runtime

            rt = Runtime.__new__(Runtime)
            rt.root, rt.conf = Path(temp), self.conf
            with patch.object(
                pd, "read_parquet", side_effect=AssertionError("Premature read")
            ):
                for name in ("test", "stress"):
                    cache = rt.root / "cache" / digest(self.h) / name
                    cache.mkdir(parents=True)
                    (cache / "metrics.parquet").touch()
                    (cache / "requests.parquet").touch()
                    with self.assertRaises(PermissionError):
                        rt.score(self.h, name)
                    with self.assertRaises(PermissionError):
                        rt.search(self.h, name, None)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            self.root = Path(temp)
            versions = {"static": self.h}
            save(self.root / "locked.json", versions)
            with self.assertRaises(PermissionError):
                check_access(self.root, self.conf, self.h, "test")
            for group in self.conf["groups"]:
                (self.root / group).mkdir()
                save(self.root / group / "harness_best.json", self.h)
                versions[group] = self.h
            save(self.root / "locked.json", versions)
            check_access(self.root, self.conf, self.h, "stress")
            with self.assertRaises(PermissionError):
                check_access(self.root, self.conf, dict(self.h, min_keep=3), "test")
            with self.assertRaises(PermissionError):
                evolve(self, "rrsi", [])


if __name__ == "__main__":
    unittest.main()
