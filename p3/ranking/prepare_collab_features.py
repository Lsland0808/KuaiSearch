#!/usr/bin/env python3
"""Phase 3 Step 1: Prepare row-aligned Tier 3 (base) + Tier 4 (+13 Agent features) NumPy matrices for 40K train & 118.5K test."""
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


BASE_SPARSE_COLS = [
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

BASE_DENSE_COLS = [
    "log_price",
    "log_fan",
    "log_follow",
    "log_item_imp",
    "item_hist_ctr",
    "query_item_bge_sim",
]

# 13 Agent structured features grouped into 3 ablation groups:
#   Group A (budget):       has_explicit_budget [S], budget_delta [D], price_missing_mask [D]
#   Group B (three_state):  hard_price_state_id [S], hard_brand_state_id [S], hard_category_state_id [S],
#                           soft_pref_match_ratio [D], missing_attr_mask [D], agent_relevance_conf [D]
#   Group C (intent_tags):  complexity_id [S], scenario_tag_id [S], tool_turns_id [S], relax_level_id [S]
AGENT_SPARSE_COLS = [
    "has_explicit_budget",
    "hard_price_state_id",
    "hard_brand_state_id",
    "hard_category_state_id",
    "complexity_id",
    "scenario_tag_id",
    "tool_turns_id",
    "relax_level_id",
]

AGENT_DENSE_COLS = [
    "budget_delta",
    "price_missing_mask",
    "soft_pref_match_ratio",
    "missing_attr_mask",
    "agent_relevance_conf",
]

AGENT_GROUPS = {
    "budget": {
        "sparse": ["has_explicit_budget"],
        "dense": ["budget_delta", "price_missing_mask"],
    },
    "three_state": {
        "sparse": ["hard_price_state_id", "hard_brand_state_id", "hard_category_state_id"],
        "dense": ["soft_pref_match_ratio", "missing_attr_mask", "agent_relevance_conf"],
    },
    "intent_tags": {
        "sparse": ["complexity_id", "scenario_tag_id", "tool_turns_id", "relax_level_id"],
        "dense": [],
    },
}


def build_vocab_map(arr: np.ndarray, min_freq: int):
    vals, cnts = np.unique(arr, return_counts=True)
    keep = vals[cnts >= min_freq]
    return {v: idx for idx, v in enumerate(keep.tolist(), start=1)}, int(len(keep) + 1)


def map_array(arr: np.ndarray, mp: dict) -> np.ndarray:
    return np.fromiter((mp.get(x, 0) for x in arr.tolist()), dtype=np.int32, count=len(arr))


def compute_bge_sim(queries: list, item_ids: np.ndarray, indices_dir: Path, bge_model_path: str) -> np.ndarray:
    emb_path = indices_dir / "bge_ft_fp16.npy"
    if not emb_path.exists():
        emb_path = indices_dir / "bge_base_fp16.npy"
    item_embs = np.load(emb_path, mmap_mode="r")
    id_map = np.load(indices_dir / "item_id_map.npy")
    id_to_idx = {int(iid): i for i, iid in enumerate(id_map)}

    uniq_q = list(dict.fromkeys(queries))
    q_to_i = {q: i for i, q in enumerate(uniq_q)}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not Path(bge_model_path).exists():
        bge_model_path = "models/bge-base-zh-v1.5"
    tok = AutoTokenizer.from_pretrained(bge_model_path)
    mod = AutoModel.from_pretrained(bge_model_path, torch_dtype=torch.float16).to(device)
    mod.eval()

    q_vecs = []
    with torch.inference_mode():
        for s in range(0, len(uniq_q), 512):
            enc = tok(uniq_q[s : s + 512], padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            cls = torch.nn.functional.normalize(mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_vecs.append(cls.float().cpu().numpy())
    q_mat = np.concatenate(q_vecs, axis=0).astype(np.float32)
    del mod
    torch.cuda.empty_cache()

    n = len(item_ids)
    sims = np.zeros(n, dtype=np.float32)
    q_idx = np.array([q_to_i[q] for q in queries], dtype=np.int64)
    it_idx = np.array([id_to_idx.get(int(iid), -1) for iid in item_ids], dtype=np.int64)
    valid = it_idx >= 0
    if np.any(valid):
        ids = np.flatnonzero(valid)
        for start in range(0, len(ids), 20000):
            ix = ids[start:start+20000]
            sims[ix] = np.sum(q_mat[q_idx[ix]] * item_embs[it_idx[ix]].astype(np.float32), axis=1)
    return sims


def load_joined_df(proc_dir: Path, rank_parquet: Path, ev_parquet: Path, smoke: int = 0):
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 16;")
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
            COALESCE(CAST(r.search_entrance AS VARCHAR), 'UNK') AS search_entrance,
            COALESCE(CAST(u.gender AS VARCHAR), 'UNK') AS gender,
            COALESCE(CAST(u.age_bucket AS VARCHAR), 'UNK') AS age_bucket,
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
            r.query_complexity,
            r.user_activity,
            r.item_popularity,
            r.price_completeness
        FROM read_parquet('{rank_parquet}', file_row_number=true) r
        LEFT JOIN read_parquet('{proc_dir / "items_enriched.parquet"}') ie ON r.target_item_id = ie.item_id
        LEFT JOIN read_parquet('{proc_dir / "users_clean.parquet"}') u ON r.user_id = u.user_id
        ORDER BY r.file_row_number
    """).df()

    if smoke > 0:
        df = df.iloc[:smoke].reset_index(drop=True)
        # Synthesize valid three-state evidence if Phase 2 parquet not yet generated during smoke
        if ev_parquet.exists():
            ev = pq.read_table(ev_parquet).to_pandas().iloc[: len(df)].reset_index(drop=True)
        else:
            rng = np.random.default_rng(42)
            ev = pq.Table.from_pydict(
                {
                    "has_explicit_budget": rng.integers(0, 2, size=len(df)),
                    "hard_price_state": rng.choice([-1, 0, 1], size=len(df)),
                    "hard_brand_state": rng.choice([-1, 0, 1], size=len(df)),
                    "hard_category_state": rng.choice([-1, 0, 1], size=len(df)),
                    "complexity": df["query_complexity"].fillna("simple_short").tolist(),
                    "scenario_tag": ["UNKNOWN"] * len(df),
                    "tool_turns": np.ones(len(df), dtype=np.int8),
                    "relax_level": np.zeros(len(df), dtype=np.int8),
                    "budget_delta": rng.normal(0, 0.5, size=len(df)).astype(np.float32),
                    "price_missing_mask": rng.integers(0, 2, size=len(df)).astype(np.float32),
                    "soft_pref_match_ratio": rng.uniform(0, 1, size=len(df)).astype(np.float32),
                    "missing_attr_mask": rng.choice([0.0, 0.5, 1.0], size=len(df)).astype(np.float32),
                    "agent_relevance_conf": rng.uniform(0.2, 0.9, size=len(df)).astype(np.float32),
                }
            ).to_pandas()
    else:
        ev = pq.read_table(ev_parquet).to_pandas()
        assert len(ev) == len(df), f"Row mismatch: rank={len(df)} vs evidence={len(ev)}"

    # Agent evidence and Tier 2 scores follow physical rank Parquet order.
    if ev_parquet.exists():
        for key in ("session_id", "target_item_id"):
            if not np.array_equal(df[key].to_numpy(), ev[key].to_numpy()):
                raise ValueError(f"Agent evidence is misaligned on {key}: {ev_parquet}")

    df["has_explicit_budget"] = ev["has_explicit_budget"].to_numpy().astype(np.int32)
    # Map three-state {-1, 0, +1} -> {1, 2, 3} (0 reserved for PAD)
    df["hard_price_state_id"] = (ev["hard_price_state"].to_numpy().astype(np.int32) + 2)
    df["hard_brand_state_id"] = (ev["hard_brand_state"].to_numpy().astype(np.int32) + 2)
    df["hard_category_state_id"] = (ev["hard_category_state"].to_numpy().astype(np.int32) + 2)
    df["complexity_id"] = ev["complexity"].fillna("simple_short").astype(str)
    df["scenario_tag_id"] = ev["scenario_tag"].fillna("UNKNOWN").astype(str)
    df["tool_turns_id"] = ev["tool_turns"].to_numpy().astype(np.int32)
    df["relax_level_id"] = ev["relax_level"].to_numpy().astype(np.int32)

    df["budget_delta"] = ev["budget_delta"].to_numpy().astype(np.float32)
    df["price_missing_mask"] = ev["price_missing_mask"].to_numpy().astype(np.float32)
    df["soft_pref_match_ratio"] = ev["soft_pref_match_ratio"].to_numpy().astype(np.float32)
    df["missing_attr_mask"] = ev["missing_attr_mask"].to_numpy().astype(np.float32)
    df["agent_relevance_conf"] = ev["agent_relevance_conf"].to_numpy().astype(np.float32)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase3.yaml")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    out_dir = Path(cfg["paths"]["collab_feat_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rcfg = cfg["ranking"]

    print("[Phase3 Feat] Loading 40K train + 118.5K test with Agent evidence...", flush=True)
    df_tr_all = load_joined_df(
        proc_dir,
        proc_dir / "agent_subset_train.parquet",
        agent_dir / "agent_item_evidence_train.parquet",
        smoke=args.smoke,
    )
    df_te = load_joined_df(
        proc_dir,
        proc_dir / "agent_subset_test_rank.parquet",
        agent_dir / "agent_item_evidence_test.parquet",
        smoke=args.smoke,
    )

    # Temporal split of train -> train (90%) / val (10%) to prevent leakage
    t_cut = float(np.quantile(df_tr_all["time_index"].to_numpy(), 1.0 - float(rcfg["val_ratio"])))
    encode_frames(df_tr_all, df_te, t_cut, cfg, out_dir, t0)


def encode_frames(df_tr_all, df_te, t_cut, cfg, out_dir, t0):
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rcfg = cfg["ranking"]
    df_tr = df_tr_all[df_tr_all["time_index"] <= t_cut].reset_index(drop=True)
    df_va = df_tr_all[df_tr_all["time_index"] > t_cut].reset_index(drop=True)

    all_sparse = BASE_SPARSE_COLS + AGENT_SPARSE_COLS
    all_dense = BASE_DENSE_COLS + AGENT_DENSE_COLS

    # Fit vocab maps strictly on df_tr
    min_freq = int(rcfg["min_freq"])
    vocabs, vocab_sizes = {}, {}
    for col in all_sparse:
        mf = 1 if col in AGENT_SPARSE_COLS or col in {"search_entrance", "gender", "age_bucket"} else min_freq
        mp, vsz = build_vocab_map(df_tr[col].to_numpy(), min_freq=mf)
        vocabs[col] = mp
        vocab_sizes[col] = vsz

    # Fit dense mean/std strictly on df_tr
    def extract_raw_dense(df):
        sim = compute_bge_sim(
            df["query"].tolist(),
            df["target_item_id"].to_numpy(),
            indices_dir,
            cfg["models"]["bge_ft_model"],
        )
        mat = np.column_stack(
            [
                np.log1p(np.maximum(df["price_yuan"].to_numpy(dtype=np.float32), 0.0)),
                np.log1p(np.maximum(df["fan_num"].to_numpy(dtype=np.float32), 0.0)),
                np.log1p(np.maximum(df["follow_num"].to_numpy(dtype=np.float32), 0.0)),
                np.log1p(np.maximum(df["item_imp"].to_numpy(dtype=np.float32), 0.0)),
                df["item_hist_ctr"].to_numpy(dtype=np.float32),
                sim,
                df["budget_delta"].to_numpy(dtype=np.float32),
                df["price_missing_mask"].to_numpy(dtype=np.float32),
                df["soft_pref_match_ratio"].to_numpy(dtype=np.float32),
                df["missing_attr_mask"].to_numpy(dtype=np.float32),
                df["agent_relevance_conf"].to_numpy(dtype=np.float32),
            ]
        ).astype(np.float32)
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    tr_dense_raw = extract_raw_dense(df_tr)
    va_dense_raw = extract_raw_dense(df_va)
    te_dense_raw = extract_raw_dense(df_te)
    mean = tr_dense_raw.mean(axis=0, keepdims=True)
    std = np.where(tr_dense_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, tr_dense_raw.std(axis=0, keepdims=True))

    item_vocab = vocabs["target_item_id"]
    seq_len = int(rcfg["seq_len_click"])

    def encode_and_save(split_name: str, df, dense_raw: np.ndarray):
        sd = out_dir / split_name
        sd.mkdir(parents=True, exist_ok=True)
        n = len(df)
        sp_mat = np.empty((n, len(all_sparse)), dtype=np.int32)
        for j, col in enumerate(all_sparse):
            sp_mat[:, j] = map_array(df[col].to_numpy(), vocabs[col])
        dn_mat = ((dense_raw - mean) / std).astype(np.float32)

        hist_mat = np.zeros((n, seq_len), dtype=np.int32)
        for i, seq in enumerate(df["recently_clicked_item_ids"].tolist()):
            if seq is not None and len(seq) > 0:
                tail = seq[-seq_len:]
                for j, iid in enumerate(tail):
                    hist_mat[i, j] = item_vocab.get(int(iid), 0)

        np.save(sd / "sparse.npy", sp_mat)
        np.save(sd / "dense.npy", dn_mat)
        np.save(sd / "hist_click.npy", hist_mat)
        np.save(sd / "y_click.npy", df["is_clicked"].to_numpy(dtype=np.float32))
        np.save(sd / "y_buy.npy", df["is_purchased"].to_numpy(dtype=np.float32))
        np.save(sd / "session_id.npy", df["session_id"].to_numpy(dtype=np.int64))
        if split_name == "test":
            for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]:
                np.save(sd / f"slice_{scol}.npy", df[scol].fillna("unknown").to_numpy(dtype=str), allow_pickle=False)

    encode_and_save("train", df_tr, tr_dense_raw)
    encode_and_save("val", df_va, va_dense_raw)
    encode_and_save("test", df_te, te_dense_raw)

    meta = {
        "base_sparse_cols": BASE_SPARSE_COLS,
        "base_dense_cols": BASE_DENSE_COLS,
        "agent_sparse_cols": AGENT_SPARSE_COLS,
        "agent_dense_cols": AGENT_DENSE_COLS,
        "all_sparse_cols": all_sparse,
        "all_dense_cols": all_dense,
        "agent_groups": AGENT_GROUPS,
        "vocab_sizes": vocab_sizes,
        "seq_len_click": seq_len,
        "n_train": len(df_tr),
        "n_val": len(df_va),
        "n_test": len(df_te),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(
        f"[Phase3 Feat] Done -> train={len(df_tr):,}, val={len(df_va):,}, test={len(df_te):,} "
        f"(sparse={len(all_sparse)}, dense={len(all_dense)}) in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
