#!/usr/bin/env python3
"""Phase 4 Step 1 (Experiment 5, H4): Millisecond Complexity Router & Pareto Frontier (GAUC/NDCG@10 vs Latency & Token Cost)."""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/agent"))

from eval_tier2_llm_rank import compute_ndcg_at_k
from metrics import compute_gauc


PRICE_RE = re.compile(r"\d+\s*(?:元|块|以内|以下|以上|左右|预算|[-~到至]\s*\d+)", re.I)
MODIFIER_RE = re.compile(r"(?:女|男|儿童|学生|秋冬|夏季|透气|加厚|防水|无线|蓝牙|新款|正品|官方|送礼|家用|户外|显瘦|大码)")


def extract_router_features(df_sess: pd.DataFrame) -> np.ndarray:
    """Fast (<0.5ms) request-side features requiring ZERO LLM calls."""
    feats = []
    for q, hlen in zip(df_sess["query"].fillna(""), df_sess["hist_len"]):
        q_s = str(q).strip()
        n_char = len(q_s)
        n_space = q_s.count(" ")
        has_num = 1.0 if re.search(r"\d", q_s) else 0.0
        has_price = 1.0 if PRICE_RE.search(q_s) else 0.0
        n_mod = float(len(MODIFIER_RE.findall(q_s)))
        is_cold = 1.0 if int(hlen) < 3 else 0.0
        feats.append([n_char, n_space, has_num, has_price, n_mod, np.log1p(int(hlen)), is_cold])
    return np.asarray(feats, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase4.yaml")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    feat_dir = Path(cfg["paths"]["collab_feat_dir"]) / "test"
    pred_dir = Path(cfg["paths"]["collab_pred_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    rcfg = cfg["router"]

    # Load latency & token benchmarks from Phase 1 (B4) and Phase 2 (Ours)
    fast_ms = float(rcfg["fast_path_default_ms"])
    slow_ms = float(rcfg["slow_path_default_ms"])
    slow_toks = float(rcfg["slow_path_default_tokens"])

    b4_path = rep_dir / "b4_hybrid.json"
    if b4_path.exists():
        b4_d = json.loads(b4_path.read_text(encoding="utf-8"))
        # Estimate fast path = BGE query encode + Faiss + lightweight ranker (~15ms)
        fast_ms = float(b4_d.get("full_test", {}).get("avg_ms_per_query", fast_ms))
    ours_path = rep_dir / "ours_agentic_search.json"
    if ours_path.exists():
        od = json.loads(ours_path.read_text(encoding="utf-8"))
        slow_ms = float(od.get("avg_ms_per_query", slow_ms))
        slow_toks = float(od.get("avg_in_tokens", 0.0)) + float(od.get("avg_out_tokens", 0.0))

    # Build session-level training data for Complexity Router from agent_subset_train.parquet
    tr_df = pq.read_table(
        proc_dir / "agent_subset_train.parquet",
        columns=["session_id", "query", "recently_clicked_item_ids", "query_complexity", "user_activity"],
    ).to_pandas()
    tr_sess = tr_df.drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    tr_sess["hist_len"] = [len(x) if x is not None else 0 for x in tr_sess["recently_clicked_item_ids"]]
    # Oracle route label: complex query OR cold-start user benefits from Agent + Tier 4
    y_tr_route = (
        (tr_sess["query_complexity"] == "complex_multi_constraint") | (tr_sess["user_activity"] == "cold_start")
    ).astype(int).to_numpy()

    X_tr = extract_router_features(tr_sess)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=int(cfg["seed"]))
    clf.fit(X_tr_s, y_tr_route)

    # Load test rank rows & Tier 3 (fast) vs Tier 4 (slow) predictions
    te_df = pq.read_table(
        proc_dir / "agent_subset_test_rank.parquet",
        columns=["session_id", "query", "recently_clicked_item_ids", "query_complexity", "user_activity"],
    ).to_pandas()
    y_click = np.load(feat_dir / "y_click.npy")
    sids = np.load(feat_dir / "session_id.npy")

    # Prefer PLE (multi-task), fallback to DCN-V2
    p_fast_path = pred_dir / "ple_tier3_ctr.npy"
    p_slow_path = pred_dir / "ple_tier4_full_ctr.npy"
    model_used = "PLE"
    if not (p_fast_path.exists() and p_slow_path.exists()):
        p_fast_path = pred_dir / "dcnv2_tier3_ctr.npy"
        p_slow_path = pred_dir / "dcnv2_tier4_full_ctr.npy"
        model_used = "DCNv2"
    p_fast = np.load(p_fast_path)
    p_slow = np.load(p_slow_path)

    # Session-level real token & latency map if available from Phase 2
    sess_tok_map = {}
    cand_pq = agent_dir / "agent_test_candidates_4k.parquet"
    if cand_pq.exists():
        cdf = pd.read_parquet(cand_pq, columns=["session_id", "in_tokens", "out_tokens"])
        for sid, it, ot in zip(cdf["session_id"], cdf["in_tokens"], cdf["out_tokens"]):
            sess_tok_map[int(sid)] = float(it) + float(ot)

    te_sess = te_df.drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    te_sess["hist_len"] = [len(x) if x is not None else 0 for x in te_sess["recently_clicked_item_ids"]]

    t_rt = time.time()
    X_te_s = scaler.transform(extract_router_features(te_sess))
    p_complex_sess = clf.predict_proba(X_te_s)[:, 1]
    router_ms_per_q = (time.time() - t_rt) * 1000.0 / max(len(te_sess), 1)
    sess_to_prob = dict(zip(te_sess["session_id"].astype(int).tolist(), p_complex_sess.tolist()))
    row_p_complex = np.array([sess_to_prob[int(s)] for s in sids], dtype=np.float32)

    # Sweep thresholds to generate Pareto frontier
    pareto_rows = []
    full_slow_gauc = compute_gauc(y_click, p_slow, sids)
    full_slow_auc = float(roc_auc_score(y_click, p_slow))
    full_slow_ndcg = compute_ndcg_at_k(y_click, p_slow, sids, k=10)

    for tau in rcfg["thresholds"]:
        tau_f = float(tau)
        use_slow_row = row_p_complex >= tau_f
        use_slow_sess = p_complex_sess >= tau_f
        slow_ratio = float(np.mean(use_slow_sess))

        p_mix = np.where(use_slow_row, p_slow, p_fast)
        auc = float(roc_auc_score(y_click, p_mix))
        gauc = compute_gauc(y_click, p_mix, sids)
        ndcg = compute_ndcg_at_k(y_click, p_mix, sids, k=10)

        avg_lat = router_ms_per_q + slow_ratio * slow_ms + (1.0 - slow_ratio) * fast_ms
        if sess_tok_map:
            tok_arr = np.array(
                [sess_tok_map.get(int(s), slow_toks) if flg else 0.0 for s, flg in zip(te_sess["session_id"], use_slow_sess)]
            )
            avg_tok = float(np.mean(tok_arr))
        else:
            avg_tok = slow_ratio * slow_toks

        gauc_drop_pct = (full_slow_gauc - gauc) / max(full_slow_gauc, 1e-6) * 100.0
        lat_save_pct = (1.0 - avg_lat / max(slow_ms, 1e-6)) * 100.0
        tok_save_pct = (1.0 - avg_tok / max(slow_toks, 1e-6)) * 100.0

        pareto_rows.append(
            {
                "threshold": tau_f,
                "slow_path_ratio": round(slow_ratio, 4),
                "CTR_AUC": round(auc, 5),
                "CTR_GAUC": round(gauc, 5),
                "NDCG@10": round(ndcg, 5),
                "gauc_drop_vs_all_slow_pct": round(gauc_drop_pct, 3),
                "avg_latency_ms": round(avg_lat, 2),
                "latency_saving_pct": round(lat_save_pct, 2),
                "avg_tokens": round(avg_tok, 2),
                "token_saving_pct": round(tok_save_pct, 2),
            }
        )

    # Pick recommended operating point: max latency saving with gauc_drop_pct <= max_metric_drop_pct
    max_drop = float(rcfg["max_metric_drop_pct"])
    feasible = [r for r in pareto_rows if r["gauc_drop_vs_all_slow_pct"] <= max_drop]
    best_pt = max(feasible, key=lambda x: x["latency_saving_pct"]) if feasible else pareto_rows[0]

    pd.DataFrame(pareto_rows).to_csv(rep_dir / "pareto_curve.csv", index=False)
    out = {
        "model_used": model_used,
        "router_inference_ms_per_query": round(router_ms_per_q, 4),
        "fast_path_ms": round(fast_ms, 2),
        "slow_path_ms": round(slow_ms, 2),
        "slow_path_tokens": round(slow_toks, 2),
        "all_slow_reference": {
            "CTR_AUC": round(full_slow_auc, 5),
            "CTR_GAUC": round(full_slow_gauc, 5),
            "NDCG@10": round(full_slow_ndcg, 5),
        },
        "recommended_operating_point": best_pt,
        "pareto_frontier": pareto_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(rep_dir / "phase4_router_pareto.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(
        f"[Phase4 Router] Best tau={best_pt['threshold']} -> slow_ratio={best_pt['slow_path_ratio']:.2%}, "
        f"GAUC={best_pt['CTR_GAUC']:.4f} (drop={best_pt['gauc_drop_vs_all_slow_pct']:.2f}%), "
        f"latency_save={best_pt['latency_saving_pct']:.1f}%, token_save={best_pt['token_saving_pct']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
