#!/usr/bin/env python3
"""Phase 1 Step 6: Prepare compact NumPy feature matrices for 17.8M KuaiSearch-Lite exposures (B8-B10)."""
import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoModel, AutoTokenizer


SPARSE_COLS = [
    "user_id",
    "target_item_id",
    "brand_id",
    "seller_id",
    "category_level1_id",
    "category_level2_id",
    "category_level3_id",
    "search_entrance",
    "gender",
    "age_bucket",
]

DENSE_COLS = [
    "log_price",
    "log_fan",
    "log_follow",
    "log_item_imp",
    "item_hist_ctr",
    "query_item_bge_sim",
]


def build_vocab_map(arr: np.ndarray, min_freq: int):
    vals, cnts = np.unique(arr, return_counts=True)
    keep = vals[cnts >= min_freq]
    # 0 = OOV / PAD, 1..K = frequent IDs
    return {v: idx for idx, v in enumerate(keep.tolist(), start=1)}, int(len(keep) + 1)


def map_array(arr: np.ndarray, mp: dict) -> np.ndarray:
    return np.fromiter((mp.get(x, 0) for x in arr.tolist()), dtype=np.int32, count=len(arr))


def encode_unique_queries(queries_unique: list, model_path: str) -> np.ndarray:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()
    embs = np.empty((len(queries_unique), model.config.hidden_size), dtype=np.float16)
    bs = 1024
    with torch.inference_mode():
        for s in range(0, len(queries_unique), bs):
            e = min(s + bs, len(queries_unique))
            enc = tokenizer(queries_unique[s:e], padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            cls = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            embs[s:e] = cls.to(torch.float16).cpu().numpy()
    return embs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rcfg = cfg["ranking"]
    out_dir = Path(rcfg["features_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    min_freq = int(rcfg["min_freq"])
    seq_len = int(rcfg["seq_len_click"])
    val_ratio = float(rcfg["val_ratio"])

    print("[Step 6] Joining rank_clean + items_enriched + users_clean in DuckDB...", flush=True)
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 20; SET memory_limit = '160GB';")

    sub_df = pq.read_table(proc_dir / "agent_subset_test_sessions.parquet", columns=["user_id", "session_id"]).to_pandas()
    con.register("agent_sub_sess", sub_df)

    df = con.execute(f"""
        SELECT
            r.user_id,
            r.session_id,
            r.time_index,
            r.target_item_id,
            COALESCE(ie.brand_id, 0) AS brand_id,
            COALESCE(ie.seller_id, 0) AS seller_id,
            COALESCE(ie.category_level1_id, 0) AS category_level1_id,
            COALESCE(ie.category_level2_id, 0) AS category_level2_id,
            COALESCE(ie.category_level3_id, 0) AS category_level3_id,
            COALESCE(r.search_entrance, 'UNK') AS search_entrance,
            COALESCE(u.gender, 'UNK') AS gender,
            COALESCE(u.age_bucket, 'UNK') AS age_bucket,
            COALESCE(r.target_item_price_yuan, 0.0) AS price_yuan,
            COALESCE(r.user_fan_number, 0) AS fan_num,
            COALESCE(r.user_follow_number, 0) AS follow_num,
            COALESCE(ie.train_imp_cnt, 0) AS item_imp,
            CASE WHEN COALESCE(ie.train_imp_cnt, 0) > 0
                 THEN CAST(ie.train_click_cnt AS DOUBLE) / ie.train_imp_cnt
                 ELSE 0.0 END AS item_hist_ctr,
            COALESCE(r.query, '') AS query,
            r.recently_clicked_item_ids,
            r.is_clicked,
            r.is_purchased,
            r.split,
            r.query_complexity,
            r.user_activity,
            r.item_popularity,
            r.price_completeness,
            CASE WHEN s.session_id IS NOT NULL THEN 1 ELSE 0 END AS is_agent_subset_test
        FROM read_parquet('{proc_dir}/rank_clean.parquet') r
        LEFT JOIN read_parquet('{proc_dir}/items_enriched.parquet') ie ON r.target_item_id = ie.item_id
        LEFT JOIN read_parquet('{proc_dir}/users_clean.parquet') u ON r.user_id = u.user_id
        LEFT JOIN agent_sub_sess s ON r.user_id = s.user_id AND r.session_id = s.session_id
    """).fetchdf()
    print(f"  Joined {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)

    # Split: train (first 95% by time_index), val (last 5% of train split by time_index), test (official test split)
    is_test = (df["split"].to_numpy() == "test")
    train_times = df.loc[~is_test, "time_index"].to_numpy()
    val_time_cutoff = np.quantile(train_times, 1.0 - val_ratio)
    is_val = (~is_test) & (df["time_index"].to_numpy() >= val_time_cutoff)
    is_train = (~is_test) & (~is_val)
    print(f"  Splits -> train={is_train.sum():,}, val={is_val.sum():,}, test={is_test.sum():,} (val_time_cutoff={val_time_cutoff:.0f})", flush=True)

    # 1. Compute query-item BGE cosine similarity using fine-tuned BGE embeddings
    print("[Step 6] Computing query-item BGE-ft cosine similarity for all 17.8M rows...", flush=True)
    t_b = time.time()
    bge_model_path = cfg["bge_ft"]["output_dir"]
    if not Path(bge_model_path).exists():
        bge_model_path = cfg["bge_ft"]["base_model"]
    emb_file = indices_dir / "bge_ft_fp16.npy"
    if not emb_file.exists():
        emb_file = indices_dir / "bge_base_fp16.npy"

    item_embs = np.load(emb_file, mmap_mode="r")
    item_id_map = np.load(indices_dir / "item_id_map.npy")
    id_to_row = {int(iid): idx for idx, iid in enumerate(item_id_map)}

    q_series = df["query"].to_numpy()
    uniq_q, q_inv = np.unique(q_series, return_inverse=True)
    print(f"  Encoding {len(uniq_q):,} unique queries with {bge_model_path}...", flush=True)
    q_embs = encode_unique_queries(uniq_q.tolist(), bge_model_path)

    target_rows = np.fromiter((id_to_row.get(int(x), 0) for x in df["target_item_id"].to_numpy()), dtype=np.int32, count=len(df))
    sim = np.empty(len(df), dtype=np.float32)
    chunk = 500_000
    for s in range(0, len(df), chunk):
        e = min(s + chunk, len(df))
        qv = q_embs[q_inv[s:e]].astype(np.float32)
        iv = item_embs[target_rows[s:e]].astype(np.float32)
        sim[s:e] = np.sum(qv * iv, axis=1)
    del q_embs, q_inv, uniq_q, target_rows
    print(f"  Computed 17.8M query-item BGE similarities in {time.time()-t_b:.1f}s (mean={sim.mean():.4f})", flush=True)

    # 2. Build sparse vocabularies strictly on is_train
    print("[Step 6] Mapping sparse IDs & recent click sequences (strictly train vocab)...", flush=True)
    sparse_mat = np.empty((len(df), len(SPARSE_COLS)), dtype=np.int32)
    vocab_sizes = {}
    item_vocab = None
    for c_i, col in enumerate(SPARSE_COLS):
        raw = df[col].to_numpy()
        mf = min_freq if col in ("user_id", "target_item_id", "brand_id", "seller_id") else 1
        mp, vsz = build_vocab_map(raw[is_train], min_freq=mf)
        sparse_mat[:, c_i] = map_array(raw, mp)
        vocab_sizes[col] = vsz
        if col == "target_item_id":
            item_vocab = mp
        print(f"  sparse[{col}]: vocab_size={vsz:,}", flush=True)

    # Map recently_clicked_item_ids using same item_vocab (for DIN target-sequence shared embedding)
    hist_seq = np.zeros((len(df), seq_len), dtype=np.int32)
    raw_seqs = df["recently_clicked_item_ids"].tolist()
    for i, seq in enumerate(raw_seqs):
        if seq is not None and len(seq) > 0:
            tail = seq[-seq_len:]
            mapped = [item_vocab.get(int(x), 0) for x in tail]
            hist_seq[i, -len(mapped) :] = mapped
    del raw_seqs, item_vocab

    # 3. Build standardized dense features (fit mean/std strictly on train)
    dense_raw = np.column_stack([
        np.log1p(np.clip(df["price_yuan"].to_numpy(dtype=np.float32), 0.0, 1e6)),
        np.log1p(np.clip(df["fan_num"].to_numpy(dtype=np.float32), 0.0, 1e9)),
        np.log1p(np.clip(df["follow_num"].to_numpy(dtype=np.float32), 0.0, 1e9)),
        np.log1p(np.clip(df["item_imp"].to_numpy(dtype=np.float32), 0.0, 1e9)),
        df["item_hist_ctr"].to_numpy(dtype=np.float32),
        sim,
    ]).astype(np.float32)
    tr_mean = dense_raw[is_train].mean(axis=0, keepdims=True)
    tr_std = dense_raw[is_train].std(axis=0, keepdims=True) + 1e-6
    dense_mat = ((dense_raw - tr_mean) / tr_std).astype(np.float32)
    del dense_raw, sim

    y_click = df["is_clicked"].to_numpy(dtype=np.float32)
    y_buy = df["is_purchased"].to_numpy(dtype=np.float32)
    sess_ids = df["session_id"].to_numpy(dtype=np.int64)

    # Save train / val / test splits as compact numpy arrays
    for sp_name, mask in [("train", is_train), ("val", is_val), ("test", is_test)]:
        sp_dir = out_dir / sp_name
        sp_dir.mkdir(parents=True, exist_ok=True)
        np.save(sp_dir / "sparse.npy", sparse_mat[mask])
        np.save(sp_dir / "dense.npy", dense_mat[mask])
        np.save(sp_dir / "hist_click.npy", hist_seq[mask])
        np.save(sp_dir / "y_click.npy", y_click[mask])
        np.save(sp_dir / "y_buy.npy", y_buy[mask])
        np.save(sp_dir / "session_id.npy", sess_ids[mask])
        if sp_name == "test":
            np.save(sp_dir / "is_agent_subset.npy", df.loc[mask, "is_agent_subset_test"].to_numpy(dtype=np.int8))
            for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]:
                np.save(sp_dir / f"slice_{scol}.npy", df.loc[mask, scol].to_numpy(dtype=str))
        print(f"  Saved {sp_name}: {int(mask.sum()):,} rows to {sp_dir}", flush=True)

    meta = {
        "sparse_cols": SPARSE_COLS,
        "dense_cols": DENSE_COLS,
        "vocab_sizes": vocab_sizes,
        "seq_len_click": seq_len,
        "counts": {"train": int(is_train.sum()), "val": int(is_val.sum()), "test": int(is_test.sum())},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[Step 6] Done in {meta['elapsed_sec']}s. Meta saved to {out_dir / 'meta.json'}", flush=True)


if __name__ == "__main__":
    main()
