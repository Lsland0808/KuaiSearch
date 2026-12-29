#!/usr/bin/env python3
"""Stage 5c: Dual-protocol latency benchmark (Protocol A: batched 4K; Protocol B: BS=1 >=200 queries breakdown)."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import get_system_prompt, parse_by_mode
from intent_cache import TrainOnlyIntentCache
from router_pipeline import fit_train_only_router
from vllm_runner import VLLMVoltaRunner, summarize_latencies


def generate_and_time_student_intents(
    tag: str,
    model_path: str,
    schema_mode: str,
    test_sessions_parquet: Path,
    out_dir: Path,
    online_n: int = 200,
    warmup: int = 20,
    smoke: int = 0,
) -> Dict:
    """Run both Protocol A (batched 4K) and Protocol B (BS=1 streaming TTFT/decode) via vLLM."""
    df = pd.read_parquet(test_sessions_parquet, columns=["session_id", "user_id", "query", "query_complexity"])
    if smoke > 0:
        df = df.iloc[:smoke].reset_index(drop=True)
    queries = df["query"].fillna("").tolist()
    sids = df["session_id"].astype(int).tolist()
    sys_prompt = get_system_prompt(schema_mode)
    msgs_all = [
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"用户查询：{q}"}]
        for q in queries
    ]
    max_new = 96 if schema_mode == "compact" else 160

    runner = VLLMVoltaRunner(model_path=model_path, dtype="float16", enable_prefix_caching=False)

    # Protocol A: Full batch offline throughput
    texts, in_toks, out_toks, batch_sec = runner.generate_batch(msgs_all, max_new_tokens=max_new)
    intents, parse_oks = [], []
    for txt, oq in zip(texts, queries):
        sc, ok = parse_by_mode(txt, oq, schema_mode)
        intents.append(sc)
        parse_oks.append(ok)

    # Save generated intents for Stage 5a/5b exact evaluation
    intent_dir = out_dir / "test_intents"
    intent_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "session_id": sids,
            "user_id": df["user_id"].astype(int).tolist(),
            "query": queries,
            "query_complexity": df["query_complexity"].fillna("simple_short").tolist(),
            "parse_ok": parse_oks,
            "tool_turns": [1] * len(sids),
            "relax_level": [0] * len(sids),
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "intent_json": [json.dumps(x, ensure_ascii=False) for x in intents],
        }
    ).to_parquet(intent_dir / f"intents_{tag}.parquet", index=False)

    # Protocol B: BS=1 online single-request latency (after warmup)
    n_on = min(online_n + warmup, len(msgs_all))
    w_n = min(warmup, max(1, n_on // 5))
    ttft_list, decode_list, total_list = [], [], []
    for i in range(n_on):
        r = runner.generate_single_timed(msgs_all[i], max_new_tokens=max_new)
        if i < w_n:
            continue
        ttft_list.append(r["ttft_ms"])
        decode_list.append(r["decode_ms"])
        total_list.append(r["total_ms"])

    runner.shutdown()

    res = {
        "tag": tag,
        "model_path": model_path,
        "schema_mode": schema_mode,
        "n_batch": len(queries),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        "avg_in_tokens": round(float(np.mean(in_toks)), 2),
        "avg_out_tokens": round(float(np.mean(out_toks)), 2),
        "protocol_a_batch_total_sec": round(batch_sec, 3),
        "protocol_a_batch_ms_per_q": round(batch_sec * 1000.0 / max(len(queries), 1), 3),
        "protocol_b_n_measured": len(total_list),
        "protocol_b_warmup": w_n,
        "protocol_b_ttft": summarize_latencies(ttft_list),
        "protocol_b_decode": summarize_latencies(decode_list),
        "protocol_b_total": summarize_latencies(total_list),
    }
    print(
        f"[LLM Bench {tag}] Batch(A)={res['protocol_a_batch_ms_per_q']:.2f} ms/q | "
        f"BS=1(B) mean={res['protocol_b_total']['mean_ms']:.2f}ms "
        f"(TTFT={res['protocol_b_ttft']['mean_ms']:.2f}ms, P95={res['protocol_b_total']['p95_ms']:.2f}ms) | "
        f"out_tok={res['avg_out_tokens']} | parse_ok={res['parse_ok_rate']:.4f}",
        flush=True,
    )
    return res


def bench_retrieval_and_filter_bs1(
    test_sessions_parquet: Path,
    cache_json: Path,
    intent_parquet: Path = None,
    online_n: int = 200,
    warmup: int = 20,
) -> Dict:
    """Measure real BS=1 latency of Router, Cache Lookup, B4 Hybrid Search, and Three-State Filter/Relax."""
    from tools import CatalogBackend
    from complexity_router import extract_router_features

    phase2_cfg = yaml.safe_load((ROOT / "p3/configs/phase2.yaml").read_text(encoding="utf-8"))
    backend = CatalogBackend(phase2_cfg, load_retrievers=True)
    cache = TrainOnlyIntentCache.load(cache_json)
    scaler, clf = fit_train_only_router(ROOT / "data/processed/agent_subset_train.parquet")

    df = pd.read_parquet(test_sessions_parquet, columns=["session_id", "query"]).head(online_n + warmup)
    queries = df["query"].fillna("").tolist()

    intent_map = {}
    if intent_parquet is not None and intent_parquet.exists():
        idf = pd.read_parquet(intent_parquet, columns=["session_id", "intent_json"])
        intent_map = {int(s): json.loads(j) for s, j in zip(idf["session_id"], idf["intent_json"])}

    router_ms, cache_ms, b4_ms, filter_ms = [], [], [], []
    w_n = min(warmup, max(1, len(queries) // 5))
    for i, (sid, q) in enumerate(zip(df["session_id"], queries)):
        row_df = pd.DataFrame({"query": [q], "hist_len": [5]})
        t0 = time.perf_counter()
        _ = clf.predict_proba(scaler.transform(extract_router_features(row_df)))
        dt_rt = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        hit = cache.lookup(q)
        dt_ca = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        cands_l, dmaps_l, _ = backend.batch_hybrid_search([q], top_k=100)
        dt_b4 = (time.perf_counter() - t2) * 1000.0

        it = intent_map.get(int(sid), hit or {"rewritten_query": q, "has_explicit_budget": 0})
        t3 = time.perf_counter()
        _ = backend.relax_and_fallback(
            cands_l[0], it, dense_scores=dmaps_l[0], min_keep=10, target_k=50, price_relax_ratio=0.2
        )
        dt_fl = (time.perf_counter() - t3) * 1000.0

        if i < w_n:
            continue
        router_ms.append(dt_rt)
        cache_ms.append(dt_ca)
        b4_ms.append(dt_b4)
        filter_ms.append(dt_fl)

    del backend
    res = {
        "n_measured": len(b4_ms),
        "warmup": w_n,
        "router": summarize_latencies(router_ms),
        "cache_lookup": summarize_latencies(cache_ms),
        "b4_hybrid_bs1": summarize_latencies(b4_ms),
        "three_state_filter_relax": summarize_latencies(filter_ms),
    }
    print(
        f"[Component Bench BS=1] Router={res['router']['mean_ms']:.3f}ms, "
        f"Cache={res['cache_lookup']['mean_ms']:.4f}ms, "
        f"B4={res['b4_hybrid_bs1']['mean_ms']:.2f}ms (P95={res['b4_hybrid_bs1']['p95_ms']:.2f}ms), "
        f"Filter={res['three_state_filter_relax']['mean_ms']:.3f}ms",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llm", "components"], required=True)
    parser.add_argument("--students", nargs="*", default=[], help="tag:model_path:schema_mode")
    parser.add_argument("--test-sessions", default="data/processed/agent_subset_test_sessions.parquet")
    parser.add_argument("--cache-json", default="runs/phase6_distill/cache/train_intent_cache.json")
    parser.add_argument("--out-dir", default="runs/phase6_distill")
    parser.add_argument("--online-n", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "llm":
        out = {}
        for spec in args.students:
            tag, model_path, schema_mode = spec.split(":")
            out[tag] = generate_and_time_student_intents(
                tag,
                model_path,
                schema_mode,
                Path(args.test_sessions),
                out_dir,
                online_n=args.online_n,
                warmup=args.warmup,
                smoke=args.smoke,
            )
        (rep_dir / "stage5_llm_latency.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        intent_pq = None
        for ip in (out_dir / "test_intents").glob("intents_*.parquet"):
            intent_pq = ip
            break
        res = bench_retrieval_and_filter_bs1(
            Path(args.test_sessions),
            Path(args.cache_json),
            intent_parquet=intent_pq,
            online_n=args.online_n if args.smoke == 0 else min(30, args.smoke),
            warmup=args.warmup if args.smoke == 0 else 5,
        )
        # Measure D6/D7 single-request PLE timing from saved Phase 3-4 timing.json if available
        p34_timing = {}
        for name in ("D6-42", "D7-42"):
            tp = ROOT / "runs/phase3_4/full-v1" / name / "timing.json"
            if tp.exists():
                td = json.loads(tp.read_text(encoding="utf-8"))
                p34_timing[name] = td
        res["ple_phase3_4_timing"] = p34_timing
        (rep_dir / "stage5_component_latency.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
