#!/usr/bin/env python3
"""Phase 1 Step 3 (B4): BM25 + Fine-tuned BGE Hybrid Retrieval (RRF / Weighted RRF + Deterministic Price Rule Filter)."""
import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from eval_bm25 import eval_metrics, load_test_sessions


PRICE_MAX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以内|以下|内|左右)")
PRICE_MIN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以上|起)")


def parse_price_bounds(query: str):
    if not query:
        return None, None
    pmin, pmax = None, None
    m_max = PRICE_MAX_RE.search(query)
    if m_max:
        val = float(m_max.group(1))
        if 1.0 <= val <= 100000.0:
            pmax = val * 1.15 if "左右" in m_max.group(0) else val
    m_min = PRICE_MIN_RE.search(query)
    if m_min:
        val = float(m_min.group(1))
        if 1.0 <= val <= 100000.0:
            pmin = val
    return pmin, pmax


def rrf_fuse(bm25_ids, dense_ids, k=60, w_bm25=0.5, w_bge=0.5, top_n=100):
    scores = defaultdict(float)
    for rank, iid in enumerate(bm25_ids, 1):
        scores[int(iid)] += w_bm25 / (k + rank)
    for rank, iid in enumerate(dense_ids, 1):
        scores[int(iid)] += w_bge / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [iid for iid, _ in fused]


def apply_price_rule_filter(cand_ids, query: str, price_map: dict, min_keep: int = 50):
    pmin, pmax = parse_price_bounds(query)
    if pmin is None and pmax is None:
        return cand_ids
    kept, violated = [], []
    for iid in cand_ids:
        price = price_map.get(iid)
        # Keep UNKNOWN price items (three-state policy: never falsely drop unknown)
        if price is None or np.isnan(price):
            kept.append(iid)
            continue
        ok = True
        if pmax is not None and price > pmax:
            ok = False
        if pmin is not None and price < pmin:
            ok = False
        if ok:
            kept.append(iid)
        else:
            violated.append(iid)
    if len(kept) < min_keep:
        kept.extend(violated[: min_keep - len(kept)])
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    rrf_k = int(cfg["hybrid"]["rrf_k"])
    w_bm25 = float(cfg["hybrid"]["w_bm25"])
    w_bge = float(cfg["hybrid"]["w_bge"])

    df, pos_sets, is_sub = load_test_sessions(proc_dir)
    queries = df["query"].fillna("").tolist()
    bm25_mat = np.load(indices_dir / "cache_bm25_test_top100.npy")
    bge_mat = np.load(indices_dir / "cache_bge_ft_test_top100.npy")

    print("[B4 Hybrid] Loading item price map for deterministic price rule filter...")
    itbl = pq.read_table(proc_dir / "items_enriched.parquet", columns=["item_id", "price_median_yuan"])
    ids_arr = itbl["item_id"].to_numpy(zero_copy_only=False)
    pr_arr = itbl["price_median_yuan"].to_numpy(zero_copy_only=False)
    valid_mask = ~np.isnan(pr_arr)
    price_map = dict(zip(ids_arr[valid_mask].tolist(), pr_arr[valid_mask].tolist()))

    # 1. Equal RRF
    eq_list = [rrf_fuse(b, d, k=rrf_k, w_bm25=0.5, w_bge=0.5, top_n=100) for b, d in zip(bm25_mat, bge_mat)]
    # 2. Weighted RRF (favoring fine-tuned BGE)
    wt_list = [rrf_fuse(b, d, k=rrf_k, w_bm25=w_bm25, w_bge=w_bge, top_n=100) for b, d in zip(bm25_mat, bge_mat)]
    # 3. Weighted RRF + Deterministic Price Rule Filter (Tier 1 official baseline)
    tier1_list = [apply_price_rule_filter(c, q, price_map, min_keep=50) for c, q in zip(wt_list, queries)]

    sub_idx = np.where(is_sub)[0].tolist()
    m_eq = eval_metrics(eq_list, pos_sets)
    m_wt = eval_metrics(wt_list, pos_sets)
    m_t1_full = eval_metrics(tier1_list, pos_sets)
    m_t1_sub = eval_metrics([tier1_list[i] for i in sub_idx], [pos_sets[i] for i in sub_idx])

    slices = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i, c in enumerate(df["query_complexity"]) if c == comp]
        slices[comp] = eval_metrics([tier1_list[i] for i in idxs], [pos_sets[i] for i in idxs])

    out = {
        "method": "B4_Hybrid_BM25_BGE_ft",
        "elapsed_sec": round(time.time() - t0, 2),
        "params": {"rrf_k": rrf_k, "w_bm25": w_bm25, "w_bge": w_bge},
        "equal_rrf_full_test": m_eq,
        "weighted_rrf_full_test": m_wt,
        "full_test": m_t1_full,
        "agent_subset_test": m_t1_sub,
        "by_query_complexity": slices,
    }
    out_path = rep_dir / "b4_hybrid.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[B4 Hybrid] Equal RRF R@50={m_eq['Recall@50']:.4f} | Weighted RRF R@50={m_wt['Recall@50']:.4f} | "
          f"Tier1 (+RuleFilter) Full R@50={m_t1_full['Recall@50']:.4f}, HR@50={m_t1_full['HR@50']:.4f}")


if __name__ == "__main__":
    main()
