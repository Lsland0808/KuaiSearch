#!/usr/bin/env python3
"""Phase 3 Step 3: Session-level 1000x Paired Bootstrap (Exp 2 & Exp 3) + 4-Slice Diagnostics (Exp 4)."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/agent"))

from eval_tier2_llm_rank import compute_ndcg_at_k
from metrics import compute_ece, evaluate_binary_predictions, evaluate_by_slices


def precompute_session_stats(y_true: np.ndarray, y_prob: np.ndarray, session_ids: np.ndarray):
    """Precompute per-session AUC, NDCG@10, and weights for fast 1000x session-level bootstrap."""
    groups = defaultdict(list)
    for idx, sid in enumerate(session_ids):
        groups[int(sid)].append(idx)

    sids = sorted(groups.keys())
    auc_vals, auc_ws = [], []
    ndcg_vals, ndcg_valid = [], []
    row_groups = []
    for sid in sids:
        idxs = groups[sid]
        row_groups.append(idxs)
        yt = y_true[idxs]
        yp = y_prob[idxs]
        pos = yt.sum()
        if len(idxs) >= 2 and 0 < pos < len(idxs):
            auc_vals.append(float(roc_auc_score(yt, yp)))
            auc_ws.append(len(idxs))
        else:
            auc_vals.append(0.0)
            auc_ws.append(0)
        if pos > 0:
            order = np.argsort(-yp)[:10]
            gains = yt[order]
            dcg = float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))
            ideal = np.sort(yt)[::-1][:10]
            idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
            ndcg_vals.append(dcg / idcg if idcg > 0 else 0.0)
            ndcg_valid.append(1)
        else:
            ndcg_vals.append(0.0)
            ndcg_valid.append(0)
    return (
        np.array(auc_vals, dtype=np.float64),
        np.array(auc_ws, dtype=np.float64),
        np.array(ndcg_vals, dtype=np.float64),
        np.array(ndcg_valid, dtype=np.float64),
        row_groups,
    )


def paired_bootstrap_sessions(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    session_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    Paired session-level bootstrap testing Delta = Metric(A) - Metric(B).
    Reports point estimate, 95% CI, and two-sided / one-sided p-value for GAUC, NDCG@10, and global AUC.
    """
    auc_a, w_a, nd_a, nv_a, groups = precompute_session_stats(y_true, prob_a, session_ids)
    auc_b, w_b, nd_b, nv_b, _ = precompute_session_stats(y_true, prob_b, session_ids)
    n_sess = len(groups)
    rng = np.random.default_rng(seed)

    gauc_diffs = np.empty(n_resamples, dtype=np.float64)
    ndcg_diffs = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        sample = rng.integers(0, n_sess, size=n_sess)
        wa_s = w_a[sample].sum()
        wb_s = w_b[sample].sum()
        ga = (auc_a[sample] * w_a[sample]).sum() / wa_s if wa_s > 0 else 0.0
        gb = (auc_b[sample] * w_b[sample]).sum() / wb_s if wb_s > 0 else 0.0
        gauc_diffs[b] = ga - gb

        nva_s = nv_a[sample].sum()
        nvb_s = nv_b[sample].sum()
        na = nd_a[sample].sum() / nva_s if nva_s > 0 else 0.0
        nb = nd_b[sample].sum() / nvb_s if nvb_s > 0 else 0.0
        ndcg_diffs[b] = na - nb

    def summarize_diff(diffs: np.ndarray, obs_a: float, obs_b: float):
        obs = obs_a - obs_b
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        # One-sided p-value for H0: A <= B
        p_one = float(np.mean(diffs <= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_one, 1.0 - p_one)))
        return {
            "metric_A": round(obs_a, 5),
            "metric_B": round(obs_b, 5),
            "delta": round(obs, 5),
            "ci95_low": round(float(lo), 5),
            "ci95_high": round(float(hi), 5),
            "p_value_one_sided": round(p_one, 5),
            "p_value_two_sided": round(p_two, 5),
            "significant_p05": bool(p_one < 0.05 and lo > 0.0),
        }

    obs_ga = float((auc_a * w_a).sum() / max(w_a.sum(), 1.0))
    obs_gb = float((auc_b * w_b).sum() / max(w_b.sum(), 1.0))
    obs_na = float(nd_a.sum() / max(nv_a.sum(), 1.0))
    obs_nb = float(nd_b.sum() / max(nv_b.sum(), 1.0))

    return {
        "n_sessions": n_sess,
        "n_resamples": n_resamples,
        "GAUC": summarize_diff(gauc_diffs, obs_ga, obs_gb),
        "NDCG@10": summarize_diff(ndcg_diffs, obs_na, obs_nb),
        "AUC_global_A": round(float(roc_auc_score(y_true, prob_a)), 5) if len(np.unique(y_true)) > 1 else None,
        "AUC_global_B": round(float(roc_auc_score(y_true, prob_b)), 5) if len(np.unique(y_true)) > 1 else None,
        "ECE_A": round(compute_ece(y_true, prob_a), 5),
        "ECE_B": round(compute_ece(y_true, prob_b), 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase3.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    feat_dir = Path(cfg["paths"]["collab_feat_dir"]) / "test"
    pred_dir = Path(cfg["paths"]["collab_pred_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    y_click = np.load(feat_dir / "y_click.npy")
    y_buy = np.load(feat_dir / "y_buy.npy")
    sids = np.load(feat_dir / "session_id.npy")
    rank = pq.read_table(Path(cfg["paths"]["processed_dir"]) / "agent_subset_test_rank.parquet",
                         columns=["session_id", "is_clicked", "is_purchased"])
    for key, values in (("session_id", sids), ("is_clicked", y_click), ("is_purchased", y_buy)):
        if not np.array_equal(rank[key].to_numpy(), values):
            raise ValueError(f"Misaligned {key}. Rebuild Phase 3 features and predictions.")
    slices = {
        scol: np.load(feat_dir / f"slice_{scol}.npy")
        for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]
    }

    n_res = 100 if args.smoke else int(cfg["bootstrap"]["n_resamples"])
    seed = int(cfg["bootstrap"]["seed"])

    def load_pred(name: str):
        p = pred_dir / name
        values = np.load(p)
        if values.shape != y_click.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid prediction vector: {p}")
        return values

    preds = {
        "din_t3": load_pred("din_tier3_ctr.npy"),
        "din_t4": load_pred("din_tier4_full_ctr.npy"),
        "dcn_t3": load_pred("dcnv2_tier3_ctr.npy"),
        "dcn_t4": load_pred("dcnv2_tier4_full_ctr.npy"),
        "dcn_wo_budget": load_pred("dcnv2_tier4_wo_budget_ctr.npy"),
        "dcn_wo_three_state": load_pred("dcnv2_tier4_wo_three_state_ctr.npy"),
        "dcn_wo_intent_tags": load_pred("dcnv2_tier4_wo_intent_tags_ctr.npy"),
        "ple_t3_ctr": load_pred("ple_tier3_ctr.npy"),
        "ple_t4_ctr": load_pred("ple_tier4_full_ctr.npy"),
        "ple_t3_ctcvr": load_pred("ple_tier3_ctcvr.npy"),
        "ple_t4_ctcvr": load_pred("ple_tier4_full_ctcvr.npy"),
        "ple_wo_budget_ctr": load_pred("ple_tier4_wo_budget_ctr.npy"),
        "ple_wo_three_state_ctr": load_pred("ple_tier4_wo_three_state_ctr.npy"),
        "ple_wo_intent_tags_ctr": load_pred("ple_tier4_wo_intent_tags_ctr.npy"),
    }
    t2_path = agent_dir / "tier2_llm_preds_test.npy"
    t2_pred = np.load(t2_path)
    if t2_pred.shape != y_click.shape or not np.isfinite(t2_pred).all():
        raise ValueError(f"Invalid Tier 2 predictions: {t2_path}")

    out = {"n_resamples": n_res, "exp2_tier3_vs_tier2": {}, "exp3_tier4_vs_tier3": {}, "exp3_ablations": {}, "exp4_slices": {}}

    # Exp 2: Tier 3 vs Tier 2 (H2)
    if t2_pred is not None:
        for name, key in [("DIN_Tier3_vs_Tier2", "din_t3"), ("DCNv2_Tier3_vs_Tier2", "dcn_t3"), ("PLE_Tier3_vs_Tier2", "ple_t3_ctr")]:
            if preds[key] is not None:
                out["exp2_tier3_vs_tier2"][name] = paired_bootstrap_sessions(y_click, preds[key], t2_pred, sids, n_res, seed)

    # Exp 3: Tier 4 vs Tier 3 (H3 core innovation)
    pairs_exp3 = [
        ("DIN_CTR", "din_t4", "din_t3", y_click),
        ("DCNv2_CTR", "dcn_t4", "dcn_t3", y_click),
        ("PLE_CTR", "ple_t4_ctr", "ple_t3_ctr", y_click),
        ("PLE_CTCVR", "ple_t4_ctcvr", "ple_t3_ctcvr", y_buy),
    ]
    for label, ka, kb, yt in pairs_exp3:
        if preds[ka] is not None and preds[kb] is not None:
            out["exp3_tier4_vs_tier3"][label] = paired_bootstrap_sessions(yt, preds[ka], preds[kb], sids, n_res, seed)

    # Exp 3 Ablations: Full Tier 4 vs w/o Group (shows contribution of each removed group)
    abl_pairs = [
        ("DCNv2_full_vs_wo_budget", "dcn_t4", "dcn_wo_budget"),
        ("DCNv2_full_vs_wo_three_state", "dcn_t4", "dcn_wo_three_state"),
        ("DCNv2_full_vs_wo_intent_tags", "dcn_t4", "dcn_wo_intent_tags"),
        ("PLE_full_vs_wo_budget", "ple_t4_ctr", "ple_wo_budget_ctr"),
        ("PLE_full_vs_wo_three_state", "ple_t4_ctr", "ple_wo_three_state_ctr"),
        ("PLE_full_vs_wo_intent_tags", "ple_t4_ctr", "ple_wo_intent_tags_ctr"),
    ]
    for label, ka, kb in abl_pairs:
        if preds[ka] is not None and preds[kb] is not None:
            out["exp3_ablations"][label] = paired_bootstrap_sessions(y_click, preds[ka], preds[kb], sids, n_res, seed)

    # Exp 4: 4 Diagnostic Slices across Tier 2 / Tier 3 / Tier 4
    slice_models = [
        ("Tier2_LLM", t2_pred),
        ("Tier3_DCNv2", preds["dcn_t3"]),
        ("Tier4_DCNv2", preds["dcn_t4"]),
        ("Tier3_PLE_CTR", preds["ple_t3_ctr"]),
        ("Tier4_PLE_CTR", preds["ple_t4_ctr"]),
    ]
    for mname, mp in slice_models:
        if mp is not None:
            out["exp4_slices"][mname] = evaluate_by_slices(y_click, mp, sids, slices)

    out["elapsed_sec"] = round(time.time() - t0, 2)
    with open(rep_dir / "phase3_bootstrap_slices.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[Phase3 Bootstrap & Slices] Done in {out['elapsed_sec']:.1f}s -> p3/reports/phase3_bootstrap_slices.json", flush=True)


if __name__ == "__main__":
    main()
