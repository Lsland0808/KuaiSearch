#!/usr/bin/env python3
"""Stage 1: Build leak-free full_schema & compact_schema SFT distillation datasets from 7B teacher cache."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import (
    COMPACT_INTENT_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    from_compact_schema,
    to_compact_target_json,
    to_full_target_json,
)


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(f"[build_distill_data] ASSERTION FAILED: {msg}")


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _verify_roundtrip(intent: Dict, query: str) -> bool:
    c_str = to_compact_target_json(intent)
    restored, ok = from_compact_schema(c_str, query)
    if ok != 1:
        return False
    for k in (
        "complexity",
        "target_category",
        "scenario_tag",
        "budget_min",
        "budget_max",
        "has_explicit_budget",
        "must_brands",
        "must_attrs",
        "soft_prefs",
        "rewritten_query",
    ):
        a, b = intent.get(k), restored.get(k)
        if k in ("budget_min", "budget_max"):
            if a is None and b is None:
                continue
            if a is None or b is None or abs(float(a) - float(b)) > 1e-2:
                return False
        elif k == "rewritten_query":
            if (a or query) != b:
                return False
        elif a != b:
            return False
    return True


def build_distill_datasets(
    train_parquet: Path,
    test_sessions_parquet: Path,
    teacher_multi_parquet: Path,
    out_dir: Path,
    tokenizer_path: Path = None,
    smoke: int = 0,
) -> Dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    old = pd.read_parquet(
        train_parquet, columns=["session_id", "user_id", "query", "time_index"]
    )
    cut = float(old["time_index"].quantile(0.9))
    req = old.drop_duplicates(subset=["session_id"]).copy()
    _check(req["session_id"].is_unique, "duplicate session_id in req")
    _check(len(req) == 35003, f"expected 35003 unique train+val sessions, got {len(req)}")

    test_df = pd.read_parquet(test_sessions_parquet, columns=["session_id", "time_index"])
    test_sids = set(int(x) for x in test_df["session_id"].unique())
    train_val_sids = set(int(x) for x in req["session_id"].unique())
    overlap_sids = train_val_sids & test_sids
    _check(len(overlap_sids) == 0, f"data leakage! overlap sessions with test: {len(overlap_sids)}")
    _check(
        float(old["time_index"].max()) < float(test_df["time_index"].min()),
        f"chronology leak! train_max={old['time_index'].max()} >= test_min={test_df['time_index'].min()}",
    )

    # Exact Phase 3-4 split
    tr_sids = set(int(x) for x in req.loc[req["time_index"] <= cut, "session_id"])
    va_sids = set(int(x) for x in req.loc[req["time_index"] > cut, "session_id"])
    _check(len(tr_sids) == 31513, f"expected 31513 train sessions, got {len(tr_sids)}")
    _check(len(va_sids) == 3490, f"expected 3490 val sessions, got {len(va_sids)}")
    _check(tr_sids.isdisjoint(va_sids), "train and val overlap")
    _check(
        float(req.loc[req["time_index"] > cut, "time_index"].max()) < float(test_df["time_index"].min()),
        "val max time >= test min time",
    )

    multi = pd.read_parquet(teacher_multi_parquet)
    _check(multi["session_id"].is_unique, "duplicate session_id in teacher multi.parquet")
    merged = req.merge(multi, on=["session_id", "user_id", "query"], how="inner")
    _check(len(merged) == 35003, f"expected 35003 matched teacher rows, got {len(merged)}")

    merged = merged.sort_values(["time_index", "session_id"]).reset_index(drop=True)

    full_train, full_val = [], []
    compact_train, compact_val = [], []
    dropped_parse_fail = 0
    rt_ok, rt_total = 0, 0
    teacher_out_toks = []
    full_char_lens, compact_char_lens = [], []

    for row in merged.itertuples(index=False):
        if int(row.parse_ok) != 1 or not row.intent_json:
            dropped_parse_fail += 1
            continue
        intent = json.loads(row.intent_json)
        query = str(row.query or "").strip()
        if not query:
            dropped_parse_fail += 1
            continue

        rt_total += 1
        if _verify_roundtrip(intent, query):
            rt_ok += 1

        full_target = to_full_target_json(intent)
        compact_target = to_compact_target_json(intent)
        full_char_lens.append(len(full_target))
        compact_char_lens.append(len(compact_target))
        teacher_out_toks.append(int(row.out_tokens))

        user_msg = f"用户查询：{query}"
        sid = int(row.session_id)
        t_idx = float(row.time_index)

        rec_full = {
            "session_id": sid,
            "time_index": t_idx,
            "query": query,
            "system": INTENT_SYSTEM_PROMPT,
            "user": user_msg,
            "assistant": full_target,
            "intent": intent,
        }
        rec_compact = {
            "session_id": sid,
            "time_index": t_idx,
            "query": query,
            "system": COMPACT_INTENT_SYSTEM_PROMPT,
            "user": user_msg,
            "assistant": compact_target,
            "intent": intent,
        }

        if sid in tr_sids:
            full_train.append(rec_full)
            compact_train.append(rec_compact)
        elif sid in va_sids:
            full_val.append(rec_full)
            compact_val.append(rec_compact)

    if smoke > 0:
        full_train = full_train[:smoke]
        compact_train = compact_train[:smoke]
        full_val = full_val[: max(50, smoke // 4)]
        compact_val = compact_val[: max(50, smoke // 4)]

    # Optional exact tokenizer stats (fast if tokenizer available locally)
    tok_stats = {}
    if tokenizer_path is not None and tokenizer_path.exists():
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(tokenizer_path))
            sample_n = min(1000, len(full_train))
            f_lens = [len(tok.encode(r["assistant"], add_special_tokens=False)) for r in full_train[:sample_n]]
            c_lens = [len(tok.encode(r["assistant"], add_special_tokens=False)) for r in compact_train[:sample_n]]
            tok_stats = {
                "tokenizer": str(tokenizer_path),
                "sample_n": sample_n,
                "full_tokens_mean": round(float(np.mean(f_lens)), 2),
                "full_tokens_p95": round(float(np.percentile(f_lens, 95)), 2),
                "compact_tokens_mean": round(float(np.mean(c_lens)), 2),
                "compact_tokens_p95": round(float(np.percentile(c_lens, 95)), 2),
                "token_reduction_pct": round((1.0 - np.mean(c_lens) / max(np.mean(f_lens), 1e-6)) * 100.0, 2),
            }
        except Exception as e:
            tok_stats = {"error": str(e)}

    _write_jsonl(out_dir / "full_schema_train.jsonl", full_train)
    _write_jsonl(out_dir / "full_schema_val.jsonl", full_val)
    _write_jsonl(out_dir / "compact_schema_train.jsonl", compact_train)
    _write_jsonl(out_dir / "compact_schema_val.jsonl", compact_val)

    audit = {
        "cut_time_index": cut,
        "smoke": smoke,
        "total_req_sessions": int(len(req)),
        "train_sessions_expected": 31513,
        "val_sessions_expected": 3490,
        "train_rows_kept": len(full_train),
        "val_rows_kept": len(full_val),
        "dropped_parse_fail_or_empty": dropped_parse_fail,
        "overlap_with_test_sessions": len(overlap_sids),
        "chronology_ok": True,
        "val_max_time": float(req.loc[req["time_index"] > cut, "time_index"].max()),
        "test_min_time": float(test_df["time_index"].min()),
        "compact_roundtrip_ok": rt_ok,
        "compact_roundtrip_total": rt_total,
        "compact_roundtrip_rate": round(rt_ok / max(rt_total, 1), 6),
        "teacher_out_tokens_mean": round(float(np.mean(teacher_out_toks)), 2),
        "full_chars_mean": round(float(np.mean(full_char_lens)), 2),
        "compact_chars_mean": round(float(np.mean(compact_char_lens)), 2),
        "char_reduction_pct": round((1.0 - np.mean(compact_char_lens) / max(np.mean(full_char_lens), 1e-6)) * 100.0, 2),
        "tokenizer_stats": tok_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "distill_data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 1] Built train={len(full_train):,}, val={len(full_val):,}, "
        f"dropped={dropped_parse_fail}, roundtrip={rt_ok}/{rt_total} ({audit['compact_roundtrip_rate']:.4%}), "
        f"chars {audit['full_chars_mean']} -> {audit['compact_chars_mean']} (-{audit['char_reduction_pct']}%)",
        flush=True,
    )
    if tok_stats and "full_tokens_mean" in tok_stats:
        print(
            f"[Stage 1] Tokens: full={tok_stats['full_tokens_mean']} (P95={tok_stats['full_tokens_p95']}) -> "
            f"compact={tok_stats['compact_tokens_mean']} (P95={tok_stats['compact_tokens_p95']}, "
            f"-{tok_stats['token_reduction_pct']}%)",
            flush=True,
        )
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-parquet", default="data/processed/agent_subset_train.parquet")
    parser.add_argument("--test-sessions", default="data/processed/agent_subset_test_sessions.parquet")
    parser.add_argument(
        "--teacher-multi",
        default="../KuaiSearch-phase3-3/runs/phase3_3/full-v1/multi.parquet",
    )
    parser.add_argument("--out-dir", default="runs/phase6_distill/data")
    parser.add_argument("--tokenizer", default="/mnt/share/lixuanlin/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    build_distill_datasets(
        Path(args.train_parquet),
        Path(args.test_sessions),
        Path(args.teacher_multi),
        Path(args.out_dir),
        Path(args.tokenizer) if args.tokenizer else None,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
