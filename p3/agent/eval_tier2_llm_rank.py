#!/usr/bin/env python3
"""Phase 2 Step 5 (B7 / Tier 2): Pure LLM Listwise Ranking on locked 4K Stratified Agent Subset."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/ranking"))

from llm_batch import batch_generate_dual_gpu
from metrics import evaluate_binary_predictions, evaluate_by_slices
from schema import extract_json_object
from tools import CatalogBackend


LISTWISE_SYSTEM_PROMPT = (
    "你是电商搜索排序专家。给定用户的搜索词、近期历史偏好商品摘要以及一组候选商品，请预测用户点击/购买每个候选商品的可能性，并给每个候选打 0 到 100 的整数分。\n"
    "请严格输出一个合法 JSON 对象（不要额外解释），键为候选编号字符串（如\"0\",\"1\"），值为 0-100 的整数分数，例如：\n"
    '{"0": 78, "1": 42, "2": 85}'
)


def compute_ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, session_ids: np.ndarray, k: int = 10) -> float:
    groups = defaultdict(list)
    for i, sid in enumerate(session_ids):
        groups[int(sid)].append(i)
    ndcgs = []
    for idxs in groups.values():
        yt = y_true[idxs]
        if yt.sum() == 0:
            continue
        ys = y_score[idxs]
        order = np.argsort(-ys)[:k]
        gains = yt[order]
        discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
        dcg = float(np.sum(gains * discounts))
        ideal = np.sort(yt)[::-1][:k]
        idcg = float(np.sum(ideal * (1.0 / np.log2(np.arange(2, len(ideal) + 2)))))
        if idcg > 0:
            ndcgs.append(dcg / idcg)
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(cfg["paths"]["agent_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["tier2_rank"]
    win_size = int(tcfg["window_size"])
    max_hist = int(tcfg["max_hist_items"])

    df = pq.read_table(
        proc_dir / "agent_subset_test_rank.parquet",
        columns=[
            "session_id",
            "query",
            "target_item_id",
            "target_item_price_yuan",
            "recently_clicked_item_ids",
            "is_clicked",
            "is_purchased",
            "query_complexity",
            "user_activity",
            "item_popularity",
            "price_completeness",
        ],
    ).to_pandas()

    if args.smoke > 0:
        uniq_s = df["session_id"].unique()[: args.smoke]
        df = df[df["session_id"].isin(uniq_s)].reset_index(drop=True)

    n_rows = len(df)
    backend = CatalogBackend(cfg, load_retrievers=False)

    # Group rows by session_id and split each session into windows of `win_size` items
    sess_groups = defaultdict(list)
    for idx, sid in enumerate(df["session_id"].to_numpy()):
        sess_groups[int(sid)].append(idx)

    messages_list = []
    window_row_indices: List[List[int]] = []

    q_arr = df["query"].fillna("").tolist()
    iid_arr = df["target_item_id"].to_numpy()
    pr_arr = df["target_item_price_yuan"].to_numpy()
    hist_arr = df["recently_clicked_item_ids"].tolist()

    for sid, r_idxs in sess_groups.items():
        q = q_arr[r_idxs[0]]
        raw_hist = hist_arr[r_idxs[0]]
        hist_titles = []
        if raw_hist is not None:
            for hi in list(raw_hist)[-max_hist:]:
                hr = backend.id_to_row.get(int(hi))
                if hr is not None and backend.titles[hr]:
                    hist_titles.append(backend.titles[hr][:22])
        hist_str = "；".join(hist_titles) if hist_titles else "无历史记录"

        for s in range(0, len(r_idxs), win_size):
            chunk = r_idxs[s : s + win_size]
            lines = []
            for local_i, ri in enumerate(chunk):
                iid = int(iid_arr[ri])
                r = backend.id_to_row.get(iid)
                if r is not None:
                    title = (backend.titles[r] or "")[:36]
                    brand = backend.brands[r] or "未知"
                    cat = backend.cat3[r] or backend.cat2[r] or "未知"
                else:
                    title, brand, cat = f"商品{iid}", "未知", "未知"
                pv = pr_arr[ri]
                p_str = f"{float(pv):.1f}元" if (pv is not None and not np.isnan(pv)) else "价格未知"
                lines.append(f'"{local_i}": {title} | 品牌:{brand} | 类目:{cat} | {p_str}')
            u_txt = (
                f"用户查询：{q}\n"
                f"用户近期点击偏好：{hist_str}\n"
                f"候选商品列表：\n" + "\n".join(lines) + "\n"
                f"请输出每个候选编号 0-{len(chunk)-1} 的 0-100 打分 JSON。"
            )
            messages_list.append(
                [
                    {"role": "system", "content": LISTWISE_SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ]
            )
            window_row_indices.append(chunk)

    print(
        f"[B7 Tier2] Scoring {n_rows:,} exposures across {len(sess_groups):,} sessions "
        f"({len(messages_list):,} listwise windows) with Qwen2.5-7B-Instruct...",
        flush=True,
    )
    raw_outs, in_toks, out_toks, llm_sec = batch_generate_dual_gpu(
        cfg["models"]["llm_model"],
        messages_list,
        batch_size=int(tcfg["batch_size"]),
        max_input_len=1024,
        max_new_tokens=int(cfg["llm"]["listwise_max_new_tokens"]),
        tag="B7-Tier2",
    )

    preds = np.full(n_rows, 0.04, dtype=np.float32)  # fallback to ~base CTR prior on parse failure
    parse_ok_wins = 0
    for rtxt, chunk in zip(raw_outs, window_row_indices):
        obj = extract_json_object(rtxt)
        if obj is not None:
            parse_ok_wins += 1
            for local_i, ri in enumerate(chunk):
                val = obj.get(str(local_i), obj.get(local_i))
                if val is not None:
                    try:
                        sc = float(val)
                        preds[ri] = float(np.clip(sc / 100.0, 1e-4, 1.0 - 1e-4))
                    except Exception:
                        pass

    y_click = df["is_clicked"].to_numpy().astype(np.float32)
    y_buy = df["is_purchased"].to_numpy().astype(np.float32)
    sids = df["session_id"].to_numpy()

    ctr_m = evaluate_binary_predictions(y_click, preds, sids)
    ctr_m["NDCG@10"] = compute_ndcg_at_k(y_click, preds, sids, k=10)
    ctcvr_m = evaluate_binary_predictions(y_buy, preds, sids)
    ctcvr_m["NDCG@10"] = compute_ndcg_at_k(y_buy, preds, sids, k=10)
    clicked_mask = y_click == 1
    cvr_m = evaluate_binary_predictions(y_buy[clicked_mask], preds[clicked_mask], sids[clicked_mask])

    slices_dict = {
        scol: df[scol].fillna("unknown").astype(str).to_numpy()
        for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]
    }
    slice_ctr = evaluate_by_slices(y_click, preds, sids, slices_dict)

    n_sess = len(sess_groups)
    out = {
        "method": "B7_Tier2_Pure_LLM_Listwise",
        "llm_model": cfg["models"]["llm_model"],
        "n_sessions": n_sess,
        "n_exposures": n_rows,
        "n_windows": len(messages_list),
        "window_parse_ok_rate": round(parse_ok_wins / max(len(messages_list), 1), 5),
        "elapsed_sec": round(time.time() - t0, 2),
        "avg_ms_per_session": round(llm_sec * 1000.0 / max(n_sess, 1), 2),
        "avg_in_tokens_per_session": round(float(np.sum(in_toks)) / max(n_sess, 1), 2),
        "avg_out_tokens_per_session": round(float(np.sum(out_toks)) / max(n_sess, 1), 2),
        "agent_subset_test_ctr": ctr_m,
        "agent_subset_test_cvr": cvr_m,
        "agent_subset_test_ctcvr": ctcvr_m,
        "by_slices_ctr": slice_ctr,
    }

    if args.smoke == 0:
        np.save(out_dir / "tier2_llm_preds_test.npy", preds)
        with open(rep_dir / "b7_tier2_llm_rank.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print(
        f"[B7 Tier2] CTR-AUC={ctr_m['AUC']:.4f}, GAUC={ctr_m['GAUC']:.4f}, "
        f"NDCG@10={ctr_m['NDCG@10']:.4f}, ECE={ctr_m['ECE']:.5f}, "
        f"CVR-AUC={cvr_m['AUC'] if cvr_m['AUC'] is not None else -1:.4f}, "
        f"avg_ms/sess={out['avg_ms_per_session']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
