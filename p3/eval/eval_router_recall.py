#!/usr/bin/env python3
"""Evaluate end-to-end recall performance of Ours + Complexity Router (tau=0.8).

Protocol (6.63M full catalog, K=50):
  - Fits the exact Phase 4 LogisticRegression Complexity Router on
    agent_subset_train.parquet (deduplicated by session_id).
  - Regression gate: verifies tau=0.8 slow_path_ratio on the 4,000 test sessions
    reproduces Phase 4's 0.314 (±0.005).
  - Routes each session to:
      * Slow path (p_complex >= tau): Ours frozen candidates (agent_test_candidates_4k.parquet)
      * Fast path (p_complex <  tau): B4 Hybrid RRF (0.35/0.65, K=50)
  - Sweeps tau in [0.0, 0.2, 0.5, 0.8, 0.9, 1.0], computes Recall/HR/slices/empty_rate/CSR/
    estimated latency & real token savings, and runs 10,000x session-level paired Bootstrap
    with Holm correction comparing Ours+Router(0.8) vs Ours(0.0), B4(1.0), B2, and B1.
  - Evaluates the router's slow_path_ratio on Stress-500 (reporting both trigger rate and
    estimated cost; never conflating Stress-500 with native 4K).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))

from align_recall_leaderboard import (
    per_session_recall_hr,
    session_paired_bootstrap,
    summarize_predictions,
)

PRICE_RE = re.compile(r"\d+\s*(?:元|块|以内|以下|以上|左右|预算|[-~到至]\s*\d+)", re.I)
MODIFIER_RE = re.compile(r"(?:女|男|儿童|学生|秋冬|夏季|透气|加厚|防水|无线|蓝牙|新款|正品|官方|送礼|家用|户外|显瘦|大码)")
DEFAULT_TAUS = [0.0, 0.2, 0.5, 0.8, 0.9, 1.0]
PHASE4_TAU08_SLOW_RATIO = 0.314
PHASE4_RATIO_TOL = 0.005


def extract_router_features(df_sess: pd.DataFrame) -> np.ndarray:
    """Exact 7-dim zero-LLM features from p3/eval/complexity_router.py."""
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


def mix_routed_candidates(
    ours_preds: Sequence[Sequence[int]],
    fast_preds: Sequence[Sequence[int]],
    probs: np.ndarray,
    tau: float,
    top_k: int = 50,
) -> Tuple[List[List[int]], np.ndarray]:
    """Select Ours candidates where probs >= tau, else fast (B4) candidates."""
    probs = np.asarray(probs, dtype=np.float64)
    if not (len(ours_preds) == len(fast_preds) == len(probs)):
        raise ValueError("Length mismatch among ours_preds, fast_preds, and probs")
    use_slow = probs >= float(tau)
    mixed: List[List[int]] = []
    for i, flg in enumerate(use_slow):
        src = ours_preds[i] if flg else fast_preds[i]
        mixed.append([int(x) for x in src[:top_k]])
    return mixed, use_slow


def compute_routed_cost(
    use_slow: np.ndarray,
    slow_tokens: np.ndarray,
    router_ms: float,
    fast_ms: float,
    slow_ms: float,
    full_slow_tokens_mean: float,
) -> Dict[str, float]:
    """Compute slow_path_ratio, estimated latency, and real token savings."""
    use_slow = np.asarray(use_slow, dtype=bool)
    slow_tokens = np.asarray(slow_tokens, dtype=np.float64)
    slow_ratio = float(use_slow.mean())
    avg_lat = float(router_ms + slow_ratio * slow_ms + (1.0 - slow_ratio) * fast_ms)
    avg_tok = float(np.where(use_slow, slow_tokens, 0.0).mean())
    lat_save = float((1.0 - avg_lat / max(slow_ms, 1e-6)) * 100.0)
    tok_save = float((1.0 - avg_tok / max(full_slow_tokens_mean, 1e-6)) * 100.0)
    return {
        "slow_path_ratio": slow_ratio,
        "avg_latency_ms": avg_lat,
        "latency_saving_pct": lat_save,
        "avg_tokens": avg_tok,
        "token_saving_pct": tok_save,
    }


def render_router_recall_markdown(payload: Dict) -> str:
    """Render concise markdown report for Ours + Complexity Router recall evaluation."""
    gate = payload["regression_gate"]
    lines = [
        "# Ours + Complexity Router 召回性能评测报告",
        "",
        f"> 评测口径：6.63M 全库索引、`K=50`；4K 分层子集（`n={payload['n_total']}` 计空候选率与成本，`n={payload['n_pos']}` 有正反馈会话计 Recall/HR，其中复杂 `891`、简单 `1,161`）。慢路径走 `Ours` 冻结候选，快路径走 `B4 (Hybrid 0.35/0.65 RRF)`。",
        f"> 路由器回归门禁：`τ=0.8` 慢路径占比 = **`{gate['tau08_slow_ratio']:.4f}`**（Phase 4 报告值 `{gate['expected']:.4f}`，差值 `{gate['diff']:+.4f}`，{'PASS' if gate['passed'] else 'FAIL'}）。路由器单请求推理耗时 `{payload['router_ms_per_query']:.4f} ms/q`。",
        "",
        "## 1. 召回—约束—成本帕累托扫描（4K 原生子集）",
        "",
        "| 方案 / 阈值 τ | 慢路径占比 | Recall@10 | Recall@50 | HR@50 | 复杂 R@50 (`891`) | 简单 R@50 (`1,161`) | 空候选率 | `CSR_non_viol@10` | 估算延迟(ms) / 降幅 | 平均 Token / 降幅 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in payload["pareto_recall"]:
        cx = row.get("by_query_complexity", {}).get("complex_multi_constraint", {}).get("Recall@50")
        sp = row.get("by_query_complexity", {}).get("simple_short", {}).get("Recall@50")
        csr = row.get("CSR_non_violation@10")
        label = row["label"]
        lines.append(
            f"| **{label}** | `{row['slow_path_ratio']*100:.2f}%` | `{row['Recall@10']:.4f}` | `{row['Recall@50']:.4f}` | "
            f"`{row['HR@50']:.4f}` | {f'`{cx:.4f}`' if cx is not None else '—'} | {f'`{sp:.4f}`' if sp is not None else '—'} | "
            f"`{row['empty_candidate_rate']*100:.2f}%` | {f'`{csr*100:.2f}%`' if csr is not None else '—'} | "
            f"`{row['avg_latency_ms']:.1f}` / `{row['latency_saving_pct']:.1f}%` | "
            f"`{row['avg_tokens']:.1f}` / `{row['token_saving_pct']:.1f}%` |"
        )

    lines.extend([
        "",
        "## 2. 配对 Bootstrap 显著性检验（`Ours+Router(τ=0.8)` − 对照，`10,000` 次 + Holm 校正）",
        "",
        "| 对照方法 | ΔRecall@50 | 95% CI | Holm p | ΔHR@50 | HR Holm p | Δ复杂 R@50 | 复杂 Holm p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    br = payload["bootstrap_recall50"]
    bh = payload["bootstrap_hr50"]
    bc = payload["bootstrap_complex_recall50"]
    for name in sorted(br.keys()):
        r_d = br[name]
        h_d = bh[name]
        c_d = bc[name]
        lines.append(
            f"| {name} | `{r_d['delta']:+.4f}` | `[{r_d['ci'][0]:+.4f}, {r_d['ci'][1]:+.4f}]` | `{r_d['holm']:.5f}` | "
            f"`{h_d['delta']:+.4f}` | `{h_d['holm']:.5f}` | `{c_d['delta']:+.4f}` | `{c_d['holm']:.5f}` |"
        )

    st = payload.get("stress_500_router")
    if st:
        lines.extend([
            "",
            "## 3. Stress-500 路由器触发检查（高密度多约束查询）",
            "",
            f"- 在 `n={st['n_queries']}` 条 Stress-500 复杂多约束查询上，`τ=0.8` 触发慢路径（`Ours`）占比为 **`{st['slow_path_ratio']*100:.2f}%`**（`{st['n_slow']}/{st['n_queries']}`），触发快路径占比 `{st['fast_path_ratio']*100:.2f}%`（`{st['n_fast']}/{st['n_queries']}`）。",
            f"- 分布对比：`p_complex` 均值 `{st['prob_mean']:.4f}`、中位数 `{st['prob_median']:.4f}`、p10 `{st['prob_p10']:.4f}`、p90 `{st['prob_p90']:.4f}`。",
        ])
    return "\n".join(lines) + "\n"


def _compute_b1_b2_b4(queries: List[str], backend, cfg: Dict, final_k: int) -> Dict[str, List[List[int]]]:
    """Single-pass BM25, BGE-ft, and Hybrid (0.35/0.65 RRF) retrieval matching Track 1."""
    import jieba
    import torch

    rcfg = cfg["retrieval"]
    k_ch = int(rcfg.get("top_k_per_channel", 100))
    rrf_k = 60
    w_bm25, w_bge = 0.35, 0.65

    q_tokens = [[w for w in jieba.cut_for_search(q or "") if w.strip()] for q in queries]
    bm25_idx, _ = backend.bm25.retrieve(q_tokens, k=k_ch, n_threads=16, show_progress=False)
    bm25_ids = backend.item_id_map[bm25_idx]

    backend.reload_bge_gpu()
    q_embs = []
    with torch.inference_mode():
        for s in range(0, len(queries), 512):
            enc = backend.bge_tok(
                queries[s : s + 512],
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(backend.device)
            cls = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_embs.append(cls.float().cpu().numpy())
    q_embs = np.ascontiguousarray(np.concatenate(q_embs, axis=0), dtype=np.float32)
    _, dense_idx = backend.faiss_index.search(q_embs, k_ch)
    dense_ids = backend.item_id_map[np.clip(dense_idx, 0, len(backend.item_id_map) - 1)]
    backend.unload_bge_gpu()

    b1 = [[int(x) for x in row[:final_k]] for row in bm25_ids]
    b2 = [[int(x) for x in row[:final_k]] for row in dense_ids]
    b4: List[List[int]] = []
    for b_row, d_row in zip(bm25_ids, dense_ids):
        scores: Dict[int, float] = {}
        for rank, iid in enumerate(b_row):
            ii = int(iid)
            scores[ii] = scores.get(ii, 0.0) + w_bm25 / (rrf_k + rank + 1)
        for rank, iid in enumerate(d_row):
            ii = int(iid)
            scores[ii] = scores.get(ii, 0.0) + w_bge / (rrf_k + rank + 1)
        b4.append([x[0] for x in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:final_k]])
    return {"B1_BM25": b1, "B2_BGE_ft": b2, "B4_Hybrid": b4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--out-dir", default="runs/aligned_eval")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    import yaml
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from tools import CatalogBackend

    t0 = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    proc_dir = Path(cfg["paths"]["processed_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_k = int(cfg["retrieval"]["final_top_k"])

    # Load latency benchmarks consistent with Phase 4
    fast_ms = 15.0
    slow_ms = 369.79
    ours_rep = rep_dir / "ours_agentic_search.json"
    if ours_rep.exists():
        od = json.loads(ours_rep.read_text(encoding="utf-8"))
        slow_ms = float(od.get("avg_ms_per_query", slow_ms))

    # 1. Fit exact Phase 4 LogisticRegression Complexity Router
    tr_df = pq.read_table(
        proc_dir / "agent_subset_train.parquet",
        columns=["session_id", "query", "recently_clicked_item_ids", "query_complexity", "user_activity"],
    ).to_pandas()
    tr_sess = tr_df.drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    tr_sess["hist_len"] = [len(x) if x is not None else 0 for x in tr_sess["recently_clicked_item_ids"]]
    y_tr = (
        (tr_sess["query_complexity"] == "complex_multi_constraint") | (tr_sess["user_activity"] == "cold_start")
    ).astype(int).to_numpy()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(extract_router_features(tr_sess))
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=int(args.seed))
    clf.fit(X_tr_s, y_tr)

    # Compute router probabilities on test rank sessions (exact Phase 4 source)
    te_rank = pq.read_table(
        proc_dir / "agent_subset_test_rank.parquet",
        columns=["session_id", "query", "recently_clicked_item_ids"],
    ).to_pandas()
    te_sess_rank = te_rank.drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    te_sess_rank["hist_len"] = [len(x) if x is not None else 0 for x in te_sess_rank["recently_clicked_item_ids"]]
    hist_len_map = dict(
        zip(te_sess_rank["session_id"].astype(int).tolist(), te_sess_rank["hist_len"].astype(int).tolist())
    )

    t_rt = time.time()
    X_te_s = scaler.transform(extract_router_features(te_sess_rank))
    p_rank = clf.predict_proba(X_te_s)[:, 1]
    router_ms = (time.time() - t_rt) * 1000.0 / max(len(te_sess_rank), 1)
    sess_to_prob = dict(zip(te_sess_rank["session_id"].astype(int).tolist(), p_rank.tolist()))

    tau08_ratio = float(np.mean(p_rank >= 0.8))
    gate_diff = tau08_ratio - PHASE4_TAU08_SLOW_RATIO
    gate_passed = abs(gate_diff) <= PHASE4_RATIO_TOL
    if not gate_passed:
        raise ValueError(
            f"Router tau=0.8 slow_path_ratio mismatch: got {tau08_ratio:.4f}, expected {PHASE4_TAU08_SLOW_RATIO:.4f}"
        )

    # 2. Load locked 4K sessions + Ours frozen candidates (strictly aligned by session_id)
    sess_df = pd.read_parquet(proc_dir / "agent_subset_test_sessions.parquet")
    cand_df = pd.read_parquet(agent_dir / "agent_test_candidates_4k.parquet")
    cand_by_sid = cand_df.set_index(cand_df["session_id"].astype(int), verify_integrity=True)

    sids = sess_df["session_id"].astype(int).tolist()
    queries = sess_df["query"].fillna("").tolist()
    complexities = sess_df["query_complexity"].fillna("simple_short").tolist()
    probs = np.array([sess_to_prob[s] for s in sids], dtype=np.float64)

    ours_preds: List[List[int]] = []
    slow_tokens = np.zeros(len(sids), dtype=np.float64)
    intents: List[Dict] = []
    for i, sid in enumerate(sids):
        row = cand_by_sid.loc[sid]
        ours_preds.append([int(x) for x in list(row["candidate_item_ids"])[:final_k]])
        slow_tokens[i] = float(row["in_tokens"]) + float(row["out_tokens"])
        try:
            intents.append(json.loads(row["intent_json"]))
        except Exception:
            intents.append({})
    full_slow_tokens_mean = float(slow_tokens.mean())

    pos_sets: List[Set[int]] = []
    for ck, pu in zip(sess_df["clicked_item_ids"], sess_df["purchased_item_ids"]):
        s: Set[int] = set()
        if ck is not None:
            s.update(int(x) for x in ck)
        if pu is not None:
            s.update(int(x) for x in pu)
        pos_sets.append(s)
    pos_idx = [i for i, ps in enumerate(pos_sets) if len(ps) > 0]
    complex_local = [j for j, gi in enumerate(pos_idx) if complexities[gi] == "complex_multi_constraint"]

    # 3. Single-pass B1 / B2 / B4 retrieval on 6.63M catalog
    backend = CatalogBackend(cfg, load_retrievers=True)
    ret_map = _compute_b1_b2_b4(queries, backend, cfg, final_k)
    b4_preds = ret_map["B4_Hybrid"]

    # 4. Sweep thresholds for recall-constraint-cost Pareto frontier
    pareto_rows = []
    per_sess_by_tau: Dict[float, Dict[str, np.ndarray]] = {}
    for tau in DEFAULT_TAUS:
        mixed, use_slow = mix_routed_candidates(ours_preds, b4_preds, probs, tau, top_k=final_k)
        sm, ps = summarize_predictions(mixed, pos_sets, complexities, intents=intents, backend=backend)
        cost = compute_routed_cost(use_slow, slow_tokens, router_ms, fast_ms, slow_ms, full_slow_tokens_mean)
        label = (
            "τ=0.0 (全 Ours)" if tau == 0.0
            else "τ=1.0 (全 B4)" if tau == 1.0
            else f"Ours+Router (τ={tau})"
        )
        pareto_rows.append({"threshold": tau, "label": label, **cost, **sm})
        per_sess_by_tau[tau] = ps

    # 5. Paired Bootstrap: Ours+Router(0.8) vs Ours(0.0), B4(1.0), B2, B1
    ps_08 = per_sess_by_tau[0.8]
    ps_b2 = summarize_predictions(ret_map["B2_BGE_ft"], pos_sets, complexities)[1]
    ps_b1 = summarize_predictions(ret_map["B1_BM25"], pos_sets, complexities)[1]
    cmp_map = {
        "Ours (τ=0.0)": per_sess_by_tau[0.0],
        "B4_Hybrid (τ=1.0)": per_sess_by_tau[1.0],
        "B2_BGE_ft": ps_b2,
        "B1_BM25": ps_b1,
    }
    bs_r50 = session_paired_bootstrap(
        ps_08["Recall@50"], {k: v["Recall@50"] for k, v in cmp_map.items()}, reps=args.reps
    )
    bs_hr50 = session_paired_bootstrap(
        ps_08["HR@50"], {k: v["HR@50"] for k, v in cmp_map.items()}, reps=args.reps
    )
    bs_cx = session_paired_bootstrap(
        ps_08["Recall@50"][complex_local],
        {k: v["Recall@50"][complex_local] for k, v in cmp_map.items()},
        reps=args.reps,
    )

    # 6. Stress-500 router trigger distribution check
    stress_info = None
    stress_pq = agent_dir / "stress_set_500.parquet"
    if stress_pq.exists():
        sdf = pd.read_parquet(stress_pq)
        sdf_rt = pd.DataFrame(
            {
                "query": sdf["stress_query"].fillna(""),
                "hist_len": [hist_len_map.get(int(s), 0) for s in sdf["session_id"]],
            }
        )
        p_stress = clf.predict_proba(scaler.transform(extract_router_features(sdf_rt)))[:, 1]
        use_slow_st = p_stress >= 0.8
        stress_info = {
            "n_queries": int(len(sdf)),
            "slow_path_ratio": float(use_slow_st.mean()),
            "fast_path_ratio": float((~use_slow_st).mean()),
            "n_slow": int(use_slow_st.sum()),
            "n_fast": int((~use_slow_st).sum()),
            "prob_mean": float(p_stress.mean()),
            "prob_median": float(np.median(p_stress)),
            "prob_p10": float(np.quantile(p_stress, 0.10)),
            "prob_p90": float(np.quantile(p_stress, 0.90)),
        }

    payload = {
        "protocol": "6.63M full catalog, K=50, 4K stratified Agent subset (n=4000 / n=2052 pos / complex=891 / simple=1161)",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_total": len(sids),
        "n_pos": len(pos_idx),
        "router_ms_per_query": round(router_ms, 4),
        "fast_path_ms": fast_ms,
        "slow_path_ms": slow_ms,
        "full_slow_tokens_mean": round(full_slow_tokens_mean, 2),
        "regression_gate": {
            "tau08_slow_ratio": round(tau08_ratio, 5),
            "expected": PHASE4_TAU08_SLOW_RATIO,
            "diff": round(gate_diff, 5),
            "tol": PHASE4_RATIO_TOL,
            "passed": gate_passed,
        },
        "pareto_recall": pareto_rows,
        "bootstrap_recall50": bs_r50,
        "bootstrap_hr50": bs_hr50,
        "bootstrap_complex_recall50": bs_cx,
        "stress_500_router": stress_info,
    }
    (out_dir / "router_recall_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_router_recall_markdown(payload)
    (out_dir / "router_recall_eval.md").write_text(md, encoding="utf-8")
    print(f"[Router Recall] Wrote {out_dir / 'router_recall_eval.md'} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
