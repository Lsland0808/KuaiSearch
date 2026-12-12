#!/usr/bin/env python3
"""Phase 2 Step 4: Offline Identical Intent Schema + Item-Level Three-State Evidence Extraction for Phase 3 (Tier 4)."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))

from llm_batch import batch_generate_dual_gpu
from schema import INTENT_SYSTEM_PROMPT, parse_intent_schema
from tools import CatalogBackend


def compute_bge_cosine_for_pairs(
    queries: List[str],
    item_ids: np.ndarray,
    backend: CatalogBackend,
    bge_model_path: str,
    indices_dir: Path,
) -> np.ndarray:
    """Compute BGE-ft cosine similarity between rewritten_query and target_item_id using precomputed bge_ft_fp16.npy."""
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
            enc = tok(uniq_q[s : s + 512], padding=True, truncation=True, max_length=48, return_tensors="pt").to(device)
            cls = torch.nn.functional.normalize(mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_vecs.append(cls.float().cpu().numpy())
    q_mat = np.concatenate(q_vecs, axis=0).astype(np.float32)
    del mod
    torch.cuda.empty_cache()

    n = len(item_ids)
    sims = np.full(n, 0.5, dtype=np.float32)
    q_idx_arr = np.array([q_to_i[q] for q in queries], dtype=np.int64)
    it_idx_arr = np.array([id_to_idx.get(int(iid), -1) for iid in item_ids], dtype=np.int64)

    for s in range(0, n, 20_000):
        e = min(s + 20_000, n)
        valid = it_idx_arr[s:e] >= 0
        if not np.any(valid):
            continue
        qv = q_mat[q_idx_arr[s:e][valid]]
        iv = item_embs[it_idx_arr[s:e][valid]].astype(np.float32)
        dot = np.sum(qv * iv, axis=1)
        # Map cosine [-1, 1] -> [0, 1] confidence
        sims[s:e][valid] = np.clip(0.5 * (dot + 1.0), 0.0, 1.0)
    return sims


def extract_split(
    split_name: str,
    rank_parquet: Path,
    cfg: Dict,
    backend: CatalogBackend,
    out_dir: Path,
    smoke: int = 0,
    reuse_test_candidates: Path = None,
):
    t0 = time.time()
    df = pq.read_table(
        rank_parquet,
        columns=["user_id", "session_id", "query", "target_item_id"],
    ).to_pandas()
    if smoke > 0:
        uniq_s = df["session_id"].unique()[:smoke]
        df = df[df["session_id"].isin(uniq_s)].reset_index(drop=True)

    # Deduplicate by session_id for Query-level Intent Schema extraction
    sess_df = df[["session_id", "query"]].drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    sess_ids = sess_df["session_id"].to_numpy()
    sess_queries = sess_df["query"].fillna("").tolist()

    intent_by_sess: Dict[int, Dict] = {}
    turns_by_sess: Dict[int, int] = {}
    relax_by_sess: Dict[int, int] = {}

    if reuse_test_candidates is not None and reuse_test_candidates.exists() and smoke == 0:
        print(f"[Extract {split_name}] Reusing multi-turn Intent Schema from {reuse_test_candidates}", flush=True)
        cdf = pd.read_parquet(reuse_test_candidates)
        for sid, ij, tt, rl in zip(cdf["session_id"], cdf["intent_json"], cdf["tool_turns"], cdf["relax_level"]):
            intent_by_sess[int(sid)] = json.loads(ij)
            turns_by_sess[int(sid)] = int(tt)
            relax_by_sess[int(sid)] = int(rl)

    missing_idx = [i for i, sid in enumerate(sess_ids) if int(sid) not in intent_by_sess]
    if missing_idx:
        print(
            f"[Extract {split_name}] Running Qwen2.5-7B Intent Schema extraction on {len(missing_idx):,} unique sessions...",
            flush=True,
        )
        msgs = [
            [
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": f"用户查询：{sess_queries[i]}"},
            ]
            for i in missing_idx
        ]
        raw_out, _, _, _ = batch_generate_dual_gpu(
            cfg["models"]["llm_model"],
            msgs,
            batch_size=int(cfg["llm"]["batch_size"]),
            max_input_len=int(cfg["llm"]["max_input_len"]),
            max_new_tokens=int(cfg["llm"]["intent_max_new_tokens"]),
            tag=f"Intent-{split_name}",
        )
        for i, rtxt in zip(missing_idx, raw_out):
            sid = int(sess_ids[i])
            sc, _ = parse_intent_schema(rtxt, sess_queries[i])
            intent_by_sess[sid] = sc
            turns_by_sess[sid] = 1
            relax_by_sess[sid] = 0

    # Save session-level intent table
    sess_rows = []
    for sid, oq in zip(sess_ids, sess_queries):
        sid_i = int(sid)
        sc = intent_by_sess[sid_i]
        sess_rows.append(
            {
                "session_id": sid_i,
                "orig_query": oq,
                "parse_ok": int(sc["parse_ok"]),
                "complexity": sc["complexity"],
                "target_category": sc["target_category"],
                "scenario_tag": sc["scenario_tag"],
                "budget_min": sc["budget_min"],
                "budget_max": sc["budget_max"],
                "has_explicit_budget": int(sc["has_explicit_budget"]),
                "rewritten_query": sc["rewritten_query"],
                "tool_turns": turns_by_sess.get(sid_i, 1),
                "relax_level": relax_by_sess.get(sid_i, 0),
                "intent_json": json.dumps(sc, ensure_ascii=False),
            }
        )
    sess_out_df = pd.DataFrame(sess_rows)
    if smoke == 0:
        sess_out_df.to_parquet(out_dir / f"agent_intent_{split_name}.parquet", index=False)

    # Compute row-aligned item-level three-state evidence + BGE-ft cosine confidence
    row_sids = df["session_id"].to_numpy()
    row_iids = df["target_item_id"].to_numpy()
    row_rw_qs = [intent_by_sess[int(sid)]["rewritten_query"] for sid in row_sids]

    print(f"[Extract {split_name}] Computing BGE-ft relevance confidence for {len(df):,} exposures...", flush=True)
    confs = compute_bge_cosine_for_pairs(
        row_rw_qs,
        row_iids,
        backend,
        cfg["models"]["bge_ft_model"],
        Path(cfg["paths"]["indices_dir"]),
    )

    print(f"[Extract {split_name}] Computing three-state item_evidence for {len(df):,} exposures...", flush=True)
    n = len(df)
    hp = np.zeros(n, dtype=np.int8)
    hb = np.zeros(n, dtype=np.int8)
    hc = np.zeros(n, dtype=np.int8)
    bdelta = np.zeros(n, dtype=np.float32)
    pmiss = np.zeros(n, dtype=np.int8)
    sratio = np.zeros(n, dtype=np.float32)
    mmask = np.zeros(n, dtype=np.float32)
    pok = np.zeros(n, dtype=np.int8)
    hbud = np.zeros(n, dtype=np.int8)
    tturns = np.zeros(n, dtype=np.int8)
    rlvl = np.zeros(n, dtype=np.int8)
    comp_arr, scen_arr = [], []

    for i in range(n):
        sid_i = int(row_sids[i])
        it = intent_by_sess[sid_i]
        ev = backend.evaluate_item_constraints(int(row_iids[i]), it, dense_conf=float(confs[i]))
        hp[i] = ev["hard_price_state"]
        hb[i] = ev["hard_brand_state"]
        hc[i] = ev["hard_category_state"]
        bdelta[i] = ev["budget_delta"]
        pmiss[i] = ev["price_missing_mask"]
        sratio[i] = ev["soft_pref_match_ratio"]
        mmask[i] = ev["missing_attr_mask"]
        pok[i] = int(it["parse_ok"])
        hbud[i] = int(it["has_explicit_budget"])
        tturns[i] = turns_by_sess.get(sid_i, 1)
        rlvl[i] = relax_by_sess.get(sid_i, 0)
        comp_arr.append(it["complexity"])
        scen_arr.append(it["scenario_tag"] or "UNKNOWN")

    ev_df = pd.DataFrame(
        {
            "session_id": row_sids,
            "target_item_id": row_iids,
            "parse_ok": pok,
            "complexity": comp_arr,
            "scenario_tag": scen_arr,
            "has_explicit_budget": hbud,
            "tool_turns": tturns,
            "relax_level": rlvl,
            "hard_price_state": hp,
            "hard_brand_state": hb,
            "hard_category_state": hc,
            "budget_delta": bdelta,
            "price_missing_mask": pmiss,
            "soft_pref_match_ratio": sratio,
            "missing_attr_mask": mmask,
            "agent_relevance_conf": confs,
        }
    )
    if smoke == 0:
        ev_df.to_parquet(out_dir / f"agent_item_evidence_{split_name}.parquet", index=False)

    # Sanity verification
    assert set(np.unique(hp)).issubset({-1, 0, 1}), "hard_price_state out of {-1, 0, 1}"
    assert set(np.unique(hb)).issubset({-1, 0, 1}), "hard_brand_state out of {-1, 0, 1}"
    assert set(np.unique(hc)).issubset({-1, 0, 1}), "hard_category_state out of {-1, 0, 1}"
    assert not np.isnan(bdelta).any() and not np.isnan(confs).any(), "NaN detected in evidence features"
    print(
        f"[Extract {split_name}] Done ({len(ev_df):,} rows, parse_ok={float(pok.mean()):.4f}, "
        f"has_budget={float(hbud.mean()):.4f}) in {time.time() - t0:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(cfg["paths"]["agent_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = CatalogBackend(cfg, load_retrievers=False)
    extract_split(
        "train",
        proc_dir / "agent_subset_train.parquet",
        cfg,
        backend,
        out_dir,
        smoke=args.smoke,
    )
    extract_split(
        "test",
        proc_dir / "agent_subset_test_rank.parquet",
        cfg,
        backend,
        out_dir,
        smoke=args.smoke,
        reuse_test_candidates=out_dir / "agent_test_candidates_4k.parquet",
    )


if __name__ == "__main__":
    main()
