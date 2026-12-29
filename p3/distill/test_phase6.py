#!/usr/bin/env python3
"""Unit tests for Phase 6: schema round-trip, anti-leakage cache, 3-way router conservation, pool assertions."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import from_compact_schema, to_compact_target_json, to_full_target_json
from intent_cache import TrainOnlyIntentCache, normalize_query
from router_pipeline import assign_three_way_routes, summarize_route_counts
from schema import parse_intent_schema


def test_compact_schema_roundtrip_complex():
    intent = {
        "parse_ok": 1,
        "complexity": "complex_multi_constraint",
        "target_category": "运动鞋",
        "scenario_tag": "跑步",
        "budget_min": 100.0,
        "budget_max": 300.0,
        "has_explicit_budget": 1,
        "must_brands": ["李宁", "安踏"],
        "must_attrs": ["男款", "42码"],
        "soft_prefs": ["透气", "轻量"],
        "rewritten_query": "李宁 安踏 跑步 运动鞋 男",
    }
    full_s = to_full_target_json(intent)
    comp_s = to_compact_target_json(intent)
    assert len(comp_s) < len(full_s)

    restored_full, ok_f = parse_intent_schema(full_s, "跑步鞋100-300元")
    restored_comp, ok_c = from_compact_schema(comp_s, "跑步鞋100-300元")
    assert ok_f == 1 and ok_c == 1
    assert restored_comp == restored_full


def test_compact_schema_roundtrip_simple_and_malformed():
    intent = {
        "parse_ok": 1,
        "complexity": "simple_short",
        "target_category": "遛弯裤",
        "scenario_tag": "休闲",
        "budget_min": None,
        "budget_max": None,
        "has_explicit_budget": 0,
        "must_brands": [],
        "must_attrs": [],
        "soft_prefs": [],
        "rewritten_query": "遛弯裤",
    }
    comp_s = to_compact_target_json(intent)
    assert "null" not in comp_s
    restored, ok = from_compact_schema(comp_s, "遛弯裤")
    assert ok == 1
    assert restored["target_category"] == "遛弯裤"
    assert restored["has_explicit_budget"] == 0

    # Malformed output fallback still invokes regex budget extraction
    bad, ok_bad = from_compact_schema("not valid json {{{", "保温杯 50元以内")
    assert ok_bad == 0
    assert bad["has_explicit_budget"] == 1
    assert bad["budget_max"] == 50.0


def test_normalize_query():
    assert normalize_query("  ＡＢＣ　100元  以内 ") == "abc 100元 以内"


def test_intent_cache_anti_leakage(tmp_path: Path):
    tr_jsonl = tmp_path / "train.jsonl"
    te_pq = tmp_path / "test.parquet"

    # Case 1: clean disjoint sessions
    tr_jsonl.write_text(
        json.dumps({"session_id": 1, "query": "运动鞋", "intent": {"complexity": "simple_short", "target_category": "鞋"}}, ensure_ascii=False) + "\n"
        + json.dumps({"session_id": 2, "query": " 运动鞋 ", "intent": {"complexity": "simple_short", "target_category": "鞋"}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame({"session_id": [99, 100], "query": ["运动鞋", "手机壳"]}).to_parquet(te_pq, index=False)

    cache = TrainOnlyIntentCache.build_from_train_jsonl(tr_jsonl, te_pq, min_freq=1)
    assert cache.lookup("运动鞋") is not None
    assert cache.lookup("手机壳") is None
    stats, _ = cache.evaluate_on_test(te_pq)
    assert stats["cache_hit_rate"] == 0.5
    assert stats["overlap_with_test_sessions"] == 0

    # Case 2: leaking session_id must raise ValueError
    tr_leak = tmp_path / "train_leak.jsonl"
    tr_leak.write_text(
        json.dumps({"session_id": 99, "query": "运动鞋", "intent": {"complexity": "simple_short"}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        TrainOnlyIntentCache.build_from_train_jsonl(tr_leak, te_pq, min_freq=1)


def test_three_way_router_conservation():
    cache = TrainOnlyIntentCache({"运动鞋": {"complexity": "simple_short"}}, {"meta": "test"})
    df = pd.DataFrame(
        {
            "query": ["短袖", "运动鞋", "500元以内蓝牙耳机", "运动鞋"],
            "p_complex": [0.2, 0.9, 0.95, 0.85],
        }
    )
    routes = assign_three_way_routes(df, cache, tau=0.8)
    assert routes == ["fast", "cache_hit", "llm_miss", "cache_hit"]
    s = summarize_route_counts(routes)
    assert s["fast_n"] + s["cache_hit_n"] + s["llm_miss_n"] == s["total"] == 4
    assert s["complex_cache_hit_rate"] == pytest.approx(2 / 3, abs=1e-3)


def test_union_pool_constant_contract():
    """Verify eval_phase6 enforces the locked Phase 3-4 pool sizes."""
    from eval_phase6 import _check
    with pytest.raises(ValueError, match="ASSERTION FAILED"):
        _check(587 == 588, "union mixed != 588")
