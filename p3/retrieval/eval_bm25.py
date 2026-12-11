#!/usr/bin/env python3
"""Phase 1 Step 1 (B1): Full BM25 evaluation (numba-accelerated) + Top-100 cache for Hybrid."""
import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import bm25s
import jieba
import numpy as np
import pyarrow.parquet as pq
import yaml


_RETRIEVER = None


def _worker(q_chunk):
    idx, scores = _RETRIEVER.retrieve(q_chunk, k=100, n_threads=1, show_progress=False)
    return idx, scores


def eval_metrics(pred_ids_list, pos_sets):
    r10, r50, r100 = [], [], []
    hr10, hr50, hr100 = [], [], []
    for pred, pos in zip(pred_ids_list, pos_sets):
        if not pos:
            continue
        n_pos = len(pos)
        h10 = len(set(pred[:10]) & pos)
        h50 = len(set(pred[:50]) & pos)
        h100 = len(set(pred[:100]) & pos)
        r10.append(h10 / n_pos)
        r50.append(h50 / n_pos)
        r100.append(h100 / n_pos)
        hr10.append(1.0 if h10 > 0 else 0.0)
        hr50.append(1.0 if h50 > 0 else 0.0)
        hr100.append(1.0 if h100 > 0 else 0.0)
    return {
        "n_sessions": len(r50),
        "Recall@10": float(np.mean(r10)),
        "Recall@50": float(np.mean(r50)),
        "Recall@100": float(np.mean(r100)),
        "HR@10": float(np.mean(hr10)),
        "HR@50": float(np.mean(hr50)),
        "HR@100": float(np.mean(hr100)),
    }


def load_test_sessions(proc_dir: Path):
    df = pq.read_table(
        proc_dir / "recall_clean.parquet",
        columns=["user_id", "session_id", "query", "clicked_item_ids", "purchased_item_ids", "split", "query_complexity"],
    ).to_pandas()
    df = df[df["split"] == "test"].reset_index(drop=True)
    pos_sets, keep = [], []
    for i, (ck, pu) in enumerate(zip(df["clicked_item_ids"], df["purchased_item_ids"])):
        s = set()
        if ck is not None:
            s.update(int(x) for x in ck)
        if pu is not None:
            s.update(int(x) for x in pu)
        if s:
            pos_sets.append(s)
            keep.append(i)
    df = df.iloc[keep].reset_index(drop=True)
    sub_df = pq.read_table(
        proc_dir / "agent_subset_test_sessions.parquet",
        columns=["user_id", "session_id"],
    ).to_pandas()
    sub_keys = set(zip(sub_df["user_id"], sub_df["session_id"]))
    is_sub = np.array([(u, s) in sub_keys for u, s in zip(df["user_id"], df["session_id"])], dtype=bool)
    return df, pos_sets, is_sub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    df, pos_sets, is_sub = load_test_sessions(proc_dir)
    queries = df["query"].fillna("").tolist()
    item_id_map = np.load(indices_dir / "item_id_map.npy")
    print(f"[B1 BM25] Loaded {len(queries):,} full test sessions (Agent subset overlap: {int(is_sub.sum()):,})")

    jieba.setLogLevel(60)
    t0 = time.time()
    q_tokens = [[w for w in jieba.cut_for_search(q) if w.strip()] for q in queries]

    global _RETRIEVER
    _RETRIEVER = bm25s.BM25.load(str(indices_dir / "bm25s_items"), mmap=False, load_corpus=False)
    try:
        _RETRIEVER.activate_numba_scorer()
        print("[B1 BM25] Numba scorer activated! Running direct retrieve...")
        t_q = time.time()
        bm25_idx, bm25_scores = _RETRIEVER.retrieve(q_tokens, k=100, n_threads=16, show_progress=True)
        q_elapsed = time.time() - t_q
    except Exception as e:
        print(f"[B1 BM25] Numba fallback ({e}); using 16-process fork pool...")
        t_q = time.time()
        n_workers = 16
        chunk_sz = max(1, (len(q_tokens) + n_workers - 1) // n_workers)
        chunks = [q_tokens[i : i + chunk_sz] for i in range(0, len(q_tokens), chunk_sz)]
        with get_context("fork").Pool(processes=n_workers) as pool:
            res = pool.map(_worker, chunks)
        bm25_idx = np.vstack([r[0] for r in res])
        bm25_scores = np.vstack([r[1] for r in res])
        q_elapsed = time.time() - t_q

    pred_ids_mat = item_id_map[bm25_idx].astype(np.int64)
    np.save(indices_dir / "cache_bm25_test_top100.npy", pred_ids_mat)
    np.save(indices_dir / "cache_bm25_test_scores.npy", bm25_scores.astype(np.float32))
    pred_list = pred_ids_mat.tolist()

    full_m = eval_metrics(pred_list, pos_sets)
    full_m["avg_ms_per_query"] = q_elapsed * 1000.0 / len(queries)

    sub_idx = np.where(is_sub)[0].tolist()
    sub_m = eval_metrics([pred_list[i] for i in sub_idx], [pos_sets[i] for i in sub_idx])

    slices = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i, c in enumerate(df["query_complexity"]) if c == comp]
        slices[comp] = eval_metrics([pred_list[i] for i in idxs], [pos_sets[i] for i in idxs])

    out = {
        "method": "B1_BM25",
        "elapsed_sec": round(time.time() - t0, 2),
        "full_test": full_m,
        "agent_subset_test": sub_m,
        "by_query_complexity": slices,
    }
    out_path = rep_dir / "b1_bm25.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[B1 BM25] Done in {out['elapsed_sec']}s -> Full R@50={full_m['Recall@50']:.4f}, HR@50={full_m['HR@50']:.4f}, R@10={full_m['Recall@10']:.4f}")
    print(f"  Saved metrics to {out_path} and Top-100 cache to {indices_dir / 'cache_bm25_test_top100.npy'}")


if __name__ == "__main__":
    main()
