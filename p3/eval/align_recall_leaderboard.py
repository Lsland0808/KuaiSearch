#!/usr/bin/env python3
"""Track 1: Align recall and constraint-aware search baselines to Ours protocol.

Protocol (6.63M full catalog, K=50):
  - Native 4K Stratified Agent Subset (n=4,000 total for empty_candidate_rate;
    n=2,052 positive sessions for Recall/HR; complex_multi_constraint=891, simple_short=1,161).
  - Independent Stress-500 set (n=500; has_price=300, price_unknown=200),
    filling in B6b (Naive ReAct) if missing.
  - Session-level 10,000x paired Bootstrap with Holm correction for
    Ours - {B1, B2, B4, B5, B6a, B6b}.
  - B3 (LC-Rec, 1.20M active-item Trie pool) is STRICTLY excluded from the
    6.63M main leaderboard and recorded only as an explicit footnote reference.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))


def per_session_recall_hr(
    pred_ids: Sequence[Sequence[int]],
    pos_sets: Sequence[Set[int]],
    ks: Tuple[int, ...] = (10, 50),
) -> Dict[str, np.ndarray]:
    """Compute per-session Recall@K and HR@K arrays for positive sessions."""
    n = len(pred_ids)
    out = {f"Recall@{k}": np.zeros(n, dtype=np.float64) for k in ks}
    out.update({f"HR@{k}": np.zeros(n, dtype=np.float64) for k in ks})
    for i, (preds, pos) in enumerate(zip(pred_ids, pos_sets)):
        if not pos:
            continue
        denom = float(len(pos))
        for k in ks:
            top_k = set(int(x) for x in preds[:k])
            hits = len(top_k & pos)
            out[f"Recall@{k}"][i] = hits / denom
            out[f"HR@{k}"][i] = 1.0 if hits > 0 else 0.0
    return out


def session_paired_bootstrap(
    ours_vals: np.ndarray,
    baselines: Dict[str, np.ndarray],
    reps: int = 10000,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Two-sided paired Bootstrap (Ours - baseline) with Holm correction."""
    ours_vals = np.asarray(ours_vals, dtype=np.float64)
    n = len(ours_vals)
    results: Dict[str, Dict] = {}
    if n == 0:
        return results
    for name, b_vals in baselines.items():
        b_vals = np.asarray(b_vals, dtype=np.float64)
        if len(b_vals) != n:
            raise ValueError(f"Unpaired session lengths for {name}: {len(b_vals)} vs {n}")
        diff = ours_vals - b_vals
        delta = float(diff.mean())
        rng = np.random.default_rng(seed)
        samples = np.empty(reps, dtype=np.float64)
        chunk = 500
        for s in range(0, reps, chunk):
            e = min(s + chunk, reps)
            idx = rng.integers(0, n, size=(e - s, n))
            samples[s:e] = diff[idx].mean(axis=1)
        p_val = float((1 + np.sum(np.abs(samples - delta) >= abs(delta))) / (reps + 1))
        ci_lo, ci_hi = np.quantile(samples, [0.025, 0.975]).tolist()
        results[name] = {
            "n": int(n),
            "delta": delta,
            "ci": [float(ci_lo), float(ci_hi)],
            "p": p_val,
        }
    # Holm step-down adjustment
    order = sorted(results.keys(), key=lambda k: results[k]["p"])
    m = len(order)
    running_max = 0.0
    for i, k in enumerate(order):
        adj = min(1.0, results[k]["p"] * (m - i))
        running_max = max(running_max, adj)
        results[k]["holm"] = float(running_max)
    return results


def summarize_predictions(
    pred_ids: Sequence[Sequence[int]],
    pos_sets: Sequence[Set[int]],
    complexities: Sequence[str],
    intents: Optional[Sequence[Dict]] = None,
    backend=None,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Summarize Recall/HR/empty rate/CSR on the locked 4K subset."""
    pos_idx = [i for i, ps in enumerate(pos_sets) if len(ps) > 0]
    pos_preds = [pred_ids[i] for i in pos_idx]
    pos_gt = [pos_sets[i] for i in pos_idx]
    per_sess = per_session_recall_hr(pos_preds, pos_gt, ks=(10, 50))
    summary = {
        "n_total": len(pred_ids),
        "n_pos_sessions": len(pos_idx),
        "Recall@10": float(per_sess["Recall@10"].mean()) if pos_idx else 0.0,
        "Recall@50": float(per_sess["Recall@50"].mean()) if pos_idx else 0.0,
        "HR@10": float(per_sess["HR@10"].mean()) if pos_idx else 0.0,
        "HR@50": float(per_sess["HR@50"].mean()) if pos_idx else 0.0,
        "empty_candidate_rate": float(np.mean([1.0 if len(p) == 0 else 0.0 for p in pred_ids])) if pred_ids else 0.0,
        "CSR_strict@10": None,
        "CSR_non_violation@10": None,
    }
    if backend is not None and intents is not None:
        csr = backend.compute_three_state_csr(pred_ids, intents, top_k=10)
        summary["CSR_strict@10"] = float(csr["CSR_strict@10"]) if csr.get("CSR_strict@10") is not None else None
        summary["CSR_non_violation@10"] = (
            float(csr["CSR_non_violation@10"]) if csr.get("CSR_non_violation@10") is not None else None
        )
        summary["constrained_sessions"] = int(csr.get("constrained_sessions", 0))

    slices = {}
    for comp in ("complex_multi_constraint", "simple_short"):
        local_idxs = [j for j, gi in enumerate(pos_idx) if complexities[gi] == comp]
        all_idxs = [i for i, c in enumerate(complexities) if c == comp]
        if local_idxs:
            slices[comp] = {
                "n_pos_sessions": len(local_idxs),
                "n_total": len(all_idxs),
                "Recall@10": float(per_sess["Recall@10"][local_idxs].mean()),
                "Recall@50": float(per_sess["Recall@50"][local_idxs].mean()),
                "HR@50": float(per_sess["HR@50"][local_idxs].mean()),
                "empty_candidate_rate": float(
                    np.mean([1.0 if len(pred_ids[i]) == 0 else 0.0 for i in all_idxs])
                ),
            }
    summary["by_query_complexity"] = slices
    return summary, per_sess


def load_cached_preds(path: Path, n_expected: int) -> Optional[List[List[int]]]:
    """Load saved per-session top-K predictions from parquet/jsonl if available."""
    if not path.exists():
        return None
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for col in ("candidate_item_ids", "pred_ids", "final_preds", "item_ids", "candidates"):
            if col in df.columns and len(df) == n_expected:
                return [[int(x) for x in row] for row in df[col].tolist()]
    elif path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) == n_expected:
            for key in ("candidate_item_ids", "pred_ids", "final_preds", "item_ids", "candidates"):
                if rows and key in rows[0]:
                    return [[int(x) for x in r[key]] for r in rows]
    return None


def _run_b6b_on_queries(queries: List[str], cfg: Dict, backend, tag_prefix: str = "Stress-B6b") -> List[List[int]]:
    """Run B6b (Naive ReAct: multi-turn, strict_unknown_reject=True, NO relaxation)."""
    from llm_batch import batch_generate_dual_gpu
    from run_b6_baselines import _format_cand_summary, _merge_candidates
    from schema import (
        INTENT_SYSTEM_PROMPT,
        TURN_DECISION_SYSTEM_PROMPT,
        parse_intent_schema,
        parse_turn_decision,
    )

    lcfg = cfg["llm"]
    llm_model = cfg["models"]["llm_model"]
    final_k = int(cfg["retrieval"]["final_top_k"])
    max_turns = int(cfg["agent"]["max_turns"])

    t1_msgs = [
        [{"role": "system", "content": INTENT_SYSTEM_PROMPT}, {"role": "user", "content": f"用户查询：{q}"}]
        for q in queries
    ]
    raw_t1, _, _, _ = batch_generate_dual_gpu(
        llm_model,
        t1_msgs,
        batch_size=int(lcfg["batch_size"]),
        max_input_len=int(lcfg["max_input_len"]),
        max_new_tokens=int(lcfg["intent_max_new_tokens"]),
        tag=f"{tag_prefix}-T1",
    )
    intents = [parse_intent_schema(r, q)[0] for r, q in zip(raw_t1, queries)]
    rw_qs = [f"{q} {it['rewritten_query']}" for q, it in zip(queries, intents)]
    cands, dscores, _ = backend.batch_hybrid_search(rw_qs, top_k=100)
    preds = [
        backend.attribute_price_filter(c, it, dense_scores=dm, strict_unknown_reject=True)[0]
        for c, it, dm in zip(cands, intents, dscores)
    ]

    active = list(range(len(queries)))
    for turn in range(2, max_turns + 1):
        if not active:
            break
        msgs = []
        for idx in active:
            summary_txt = _format_cand_summary(backend, preds[idx], limit=5)
            u_txt = (
                f"用户查询：{queries[idx]}\n"
                f"当前已过滤候选数：{len(preds[idx])}\n"
                f"候选示例：\n{summary_txt}\n"
                "请决定下一步动作（re_search / item_detail_lookup / done）并输出 JSON。"
            )
            msgs.append(
                [
                    {"role": "system", "content": TURN_DECISION_SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ]
            )
        raw_td, _, _, _ = batch_generate_dual_gpu(
            llm_model,
            msgs,
            batch_size=int(lcfg["batch_size"]),
            max_input_len=int(lcfg["max_input_len"]),
            max_new_tokens=int(lcfg["turn_max_new_tokens"]),
            tag=f"{tag_prefix}-T{turn}",
        )
        next_active = []
        re_idxs, re_qs = [], []
        for idx, rtxt in zip(active, raw_td):
            dec, _ = parse_turn_decision(rtxt)
            act = dec.get("action", "finish")
            q_new = dec.get("query_text", "")
            if act == "hybrid_search" and q_new:
                re_idxs.append(idx)
                re_qs.append(str(q_new))
                next_active.append(idx)
        if re_qs:
            new_cands, new_ds, _ = backend.batch_hybrid_search(re_qs, top_k=100)
            for idx, nc, nd in zip(re_idxs, new_cands, new_ds):
                merged = _merge_candidates(cands[idx], nc, max_n=150)
                cands[idx] = merged
                # Re-filter with strict binary filtering (no UNKNOWN preservation, no relax)
                preds[idx] = backend.attribute_price_filter(
                    merged, intents[idx], dense_scores=nd, strict_unknown_reject=True
                )[0]
        active = next_active

    return [p[:final_k] for p in preds]


def render_recall_markdown(
    native_table: Dict[str, Dict],
    bootstrap_r50: Dict[str, Dict],
    bootstrap_hr50: Dict[str, Dict],
    bootstrap_complex_r50: Dict[str, Dict],
    stress_table: Dict[str, Dict],
    b3_footnote: Optional[Dict] = None,
) -> str:
    """Render Track 1 aligned recall & constraint-aware leaderboard markdown."""
    lines = [
        "# Track 1：6.63M 全库召回与约束搜索同口径排行榜",
        "",
        "> 评测口径：6.63M 全库索引，`K=50` 截断；4K 分层 Agent 子集（`n=4,000` 计空候选率；`n=2,052` 有正反馈会话计 Recall/HR，其中复杂 `891`、简单 `1,161`）。Bootstrap 为 `10,000` 次会话级配对双侧检验（`Ours − Baseline`）+ Holm 校正。",
        "",
        "## 1. 4K 原生子集主排行榜（按 Recall@50 降序）",
        "",
        "| 排名 | 方法 | Recall@10 | Recall@50 | HR@50 | 复杂 R@50 (`n=891`) | 简单 R@50 (`n=1,161`) | 空候选率 | `CSR_non_viol@10` | ΔR@50 (Ours−M) | 95% CI | Holm p |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ordered = sorted(native_table.items(), key=lambda kv: kv[1].get("Recall@50", 0.0), reverse=True)
    for rank, (name, m) in enumerate(ordered, 1):
        cx = m.get("by_query_complexity", {}).get("complex_multi_constraint", {}).get("Recall@50")
        sp = m.get("by_query_complexity", {}).get("simple_short", {}).get("Recall@50")
        csr = m.get("CSR_non_violation@10")
        bs = bootstrap_r50.get(name)
        delta_s = f"{bs['delta']:+.4f}" if bs else "—"
        ci_s = f"[{bs['ci'][0]:+.4f}, {bs['ci'][1]:+.4f}]" if bs else "—"
        p_s = f"{bs['holm']:.5f}" if bs else "—"
        lines.append(
            f"| {rank} | **{name}** | `{m['Recall@10']:.4f}` | `{m['Recall@50']:.4f}` | `{m['HR@50']:.4f}` | "
            f"{f'`{cx:.4f}`' if cx is not None else '—'} | {f'`{sp:.4f}`' if sp is not None else '—'} | "
            f"`{m['empty_candidate_rate']*100:.2f}%` | {f'`{csr*100:.2f}%`' if csr is not None else '—'} | "
            f"{delta_s} | {ci_s} | {p_s} |"
        )

    lines.extend(["", "## 2. 复杂切片 (`n=891`) 与 HR@50 配对检验（Ours − Baseline）", ""])
    lines.append("| 对照方法 | ΔHR@50 | HR@50 95% CI | HR@50 Holm p | Δ复杂 R@50 | 复杂 95% CI | 复杂 Holm p |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name in sorted(bootstrap_hr50.keys()):
        bh = bootstrap_hr50[name]
        bc = bootstrap_complex_r50.get(name)
        bc_d = f"`{bc['delta']:+.4f}`" if bc else "—"
        bc_ci = f"`[{bc['ci'][0]:+.4f}, {bc['ci'][1]:+.4f}]`" if bc else "—"
        bc_p = f"`{bc['holm']:.5f}`" if bc else "—"
        lines.append(
            f"| {name} | `{bh['delta']:+.4f}` | `[{bh['ci'][0]:+.4f}, {bh['ci'][1]:+.4f}]` | `{bh['holm']:.5f}` | "
            f"{bc_d} | {bc_ci} | {bc_p} |"
        )

    if stress_table:
        lines.extend([
            "",
            "## 3. Stress-500 高密度多约束压力集（单列）",
            "",
            "| 方法 | Recall@50 | HR@50 | 空候选率 | `CSR_strict@10` | `CSR_non_viol@10` | `has_price` R@50 | `price_unknown` R@50 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for name, m in stress_table.items():
            hp = m.get("anchor_has_price", {}).get("Recall@50")
            pu = m.get("anchor_price_unknown", {}).get("Recall@50")
            cs_s = m.get("CSR_strict@10")
            cs_n = m.get("CSR_non_violation@10")
            lines.append(
                f"| **{name}** | `{m['Recall@50']:.4f}` | `{m['HR@50']:.4f}` | `{m['empty_candidate_rate']*100:.2f}%` | "
                f"{f'`{cs_s*100:.2f}%`' if cs_s is not None else '—'} | {f'`{cs_n*100:.2f}%`' if cs_n is not None else '—'} | "
                f"{f'`{hp:.4f}`' if hp is not None else '—'} | {f'`{pu:.4f}`' if pu is not None else '—'} |"
            )

    if b3_footnote:
        lines.extend([
            "",
            "## 脚注：不同候选库方法（不参与 6.63M 主榜排名）",
            "",
            f"- **B3 LC-Rec（mT5-base）**：Trie 约束解码池仅包含 **1,203,690 活跃商品**（非 6.63M 全库，缩小 5.5 倍且 `beam=50` 封顶），"
            f"在 4K 子集 `n=2,052` 上的参考值为 `Recall@10={b3_footnote.get('Recall@10', '—')}`、"
            f"`Recall@50={b3_footnote.get('Recall@50', '—')}`、`HR@50={b3_footnote.get('HR@50', '—')}`。",
        ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--out-dir", default="runs/aligned_eval")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--skip-stress-b6b", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import yaml
    from eval_bm25 import eval_metrics
    from eval_hybrid import apply_price_rule_filter
    from tools import CatalogBackend

    t0 = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    proc_dir = Path(cfg["paths"]["processed_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(proc_dir / "agent_subset_test_sessions.parquet")
    if args.smoke > 0:
        df = df.iloc[: args.smoke].reset_index(drop=True)
    n_total = len(df)
    queries = df["query"].fillna("").tolist()
    complexities = df["query_complexity"].fillna("simple_short").tolist()
    pos_sets: List[Set[int]] = []
    for ck, pu in zip(df["clicked_item_ids"], df["purchased_item_ids"]):
        s: Set[int] = set()
        if ck is not None:
            s.update(int(x) for x in ck)
        if pu is not None:
            s.update(int(x) for x in pu)
        pos_sets.append(s)
    pos_idx = [i for i, ps in enumerate(pos_sets) if len(ps) > 0]
    complex_local = [j for j, gi in enumerate(pos_idx) if complexities[gi] == "complex_multi_constraint"]

    backend = CatalogBackend(cfg, load_retrievers=True)
    final_k = int(cfg["retrieval"]["final_top_k"])

    # 1. Single-pass exact B1 (BM25), B2 (BGE-ft), and B4 (Hybrid RRF k=60, 0.35/0.65) on 4K subset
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

    b1_ids = [[int(x) for x in row[:final_k]] for row in bm25_ids]
    b2_ids = [[int(x) for x in row[:final_k]] for row in dense_ids]
    b4_ids: List[List[int]] = []
    for b_row, d_row in zip(bm25_ids, dense_ids):
        scores: Dict[int, float] = {}
        for rank, iid in enumerate(b_row):
            ii = int(iid)
            scores[ii] = scores.get(ii, 0.0) + w_bm25 / (rrf_k + rank + 1)
        for rank, iid in enumerate(d_row):
            ii = int(iid)
            scores[ii] = scores.get(ii, 0.0) + w_bge / (rrf_k + rank + 1)
        b4_ids.append([x[0] for x in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:final_k]])

    preds_map: Dict[str, List[List[int]]] = {
        "B1_BM25": b1_ids,
        "B2_BGE_ft": b2_ids,
        "B4_Hybrid": b4_ids,
    }

    # 2. Load cached per-session predictions for B5 / B6a / B6b / Ours when available
    cache_candidates = {
        "B5_Rewrite_B4": [agent_dir / "b5_rewrite_preds.parquet", agent_dir / "b5_rewrite_preds.jsonl"],
        "B6a_FixedWorkflow": [agent_dir / "b6a_preds.parquet", agent_dir / "b6a_preds.jsonl"],
        "B6b_NaiveReAct": [agent_dir / "b6b_preds.parquet", agent_dir / "b6b_preds.jsonl"],
        "Ours_AgenticSearch": [
            agent_dir / "agent_test_candidates_4k.parquet",
            agent_dir / "ours_agentic_preds.parquet",
            agent_dir / "ours_agentic_search_preds.parquet",
            agent_dir / "ours_preds.jsonl",
        ],
    }
    for name, cpaths in cache_candidates.items():
        for cp in cpaths:
            loaded = load_cached_preds(cp, n_total)
            if loaded is not None:
                preds_map[name] = loaded
                break

    native_table: Dict[str, Dict] = {}
    per_sess_map: Dict[str, Dict[str, np.ndarray]] = {}
    for name, pids in preds_map.items():
        sm, ps = summarize_predictions(pids, pos_sets, complexities)
        native_table[name] = sm
        per_sess_map[name] = ps

    # Fill aggregate metrics from frozen Phase 1/2 reports for any model lacking per-session caches
    report_fallbacks = {
        "B5_Rewrite_B4": rep_dir / "b5_rewrite.json",
        "B6a_FixedWorkflow": rep_dir / "b6a_workflow.json",
        "B6b_NaiveReAct": rep_dir / "b6b_naive_react.json",
        "Ours_AgenticSearch": rep_dir / "ours_agentic_search.json",
    }
    for name, rpath in report_fallbacks.items():
        if not rpath.exists():
            continue
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        sub = rep.get("agent_subset_test", {})
        if name not in native_table:
            native_table[name] = {
                "n_total": int(rep.get("n_total_sessions", 4000)),
                "n_pos_sessions": int(sub.get("n_sessions", 2052)),
                "Recall@10": sub.get("Recall@10"),
                "Recall@50": sub.get("Recall@50"),
                "HR@10": sub.get("HR@10"),
                "HR@50": sub.get("HR@50"),
                "empty_candidate_rate": sub.get("empty_candidate_rate", 0.0),
                "CSR_strict@10": sub.get("CSR_strict@10"),
                "CSR_non_violation@10": sub.get("CSR_non_violation@10"),
                "by_query_complexity": rep.get("by_query_complexity", {}),
                "source": "frozen_report_aggregate",
            }
        else:
            # Preserve exact CSR fields from official Phase 2 report if not re-scored
            for ck in ("CSR_strict@10", "CSR_non_violation@10"):
                if native_table[name].get(ck) is None and sub.get(ck) is not None:
                    native_table[name][ck] = sub[ck]

    # Paired Bootstrap (Ours - baseline) on positive sessions where per-session arrays exist
    bs_r50, bs_hr50, bs_cx_r50 = {}, {}, {}
    if "Ours_AgenticSearch" in per_sess_map:
        ours_ps = per_sess_map["Ours_AgenticSearch"]
        b_r50 = {k: v["Recall@50"] for k, v in per_sess_map.items() if k != "Ours_AgenticSearch"}
        b_hr50 = {k: v["HR@50"] for k, v in per_sess_map.items() if k != "Ours_AgenticSearch"}
        b_cx = {k: v["Recall@50"][complex_local] for k, v in per_sess_map.items() if k != "Ours_AgenticSearch"}
        bs_r50 = session_paired_bootstrap(ours_ps["Recall@50"], b_r50, reps=args.reps)
        bs_hr50 = session_paired_bootstrap(ours_ps["HR@50"], b_hr50, reps=args.reps)
        bs_cx_r50 = session_paired_bootstrap(ours_ps["Recall@50"][complex_local], b_cx, reps=args.reps)

    # 3. Stress-500 table (load existing + optionally run B6b)
    stress_table: Dict[str, Dict] = {}
    stress_rep_path = rep_dir / "phase2_stress_test.json"
    if stress_rep_path.exists():
        srep = json.loads(stress_rep_path.read_text(encoding="utf-8"))
        for key in ("B4_Hybrid_RuleFilter", "B6a_Strict_NoUnknown_NoRelax", "Ours_Agentic_ThreeState_Relax"):
            if key in srep:
                stress_table[key] = srep[key]

    stress_pq = agent_dir / "stress_set_500.parquet"
    if not args.eval_only and not args.skip_stress_b6b and stress_pq.exists():
        backend.unload_bge_gpu()
        sdf = pd.read_parquet(stress_pq)
        if args.smoke > 0:
            sdf = sdf.iloc[: args.smoke].reset_index(drop=True)
        s_queries = sdf["stress_query"].tolist()
        s_pos = [set(int(x) for x in lst) for lst in sdf["pos_item_ids"]]
        s_intents = [
            {
                "budget_min": row["gt_budget_min"],
                "budget_max": row["gt_budget_max"],
                "must_brands": [row["gt_brand"]] if row["gt_brand"] else [],
                "target_category": row["gt_category"] or "",
                "must_attrs": [],
                "soft_prefs": [],
            }
            for _, row in sdf.iterrows()
        ]
        b6b_sp = _run_b6b_on_queries(s_queries, cfg, backend, tag_prefix="Stress-B6b")
        b6b_m = eval_metrics(b6b_sp, s_pos)
        b6b_m["empty_candidate_rate"] = round(float(np.mean([1.0 if len(p) == 0 else 0.0 for p in b6b_sp])), 5)
        b6b_m.update(backend.compute_three_state_csr(b6b_sp, s_intents, top_k=10))
        for flag, fname in ((0, "anchor_has_price"), (1, "anchor_price_unknown")):
            idxs = [i for i, v in enumerate(sdf["price_missing_anchor"]) if int(v) == flag]
            if idxs:
                b6b_m[fname] = {
                    "n": len(idxs),
                    "Recall@50": round(eval_metrics([b6b_sp[i] for i in idxs], [s_pos[i] for i in idxs])["Recall@50"], 4),
                    "empty_rate": round(float(np.mean([1.0 if len(b6b_sp[i]) == 0 else 0.0 for i in idxs])), 4),
                }
        stress_table["B6b_NaiveReAct_NoUnknown_NoRelax"] = b6b_m

    # 4. B3 footnote (never mixed into 6.63M table)
    b3_footnote = None
    b3_path = rep_dir / "b3_lcrec.json"
    if b3_path.exists():
        b3_rep = json.loads(b3_path.read_text(encoding="utf-8"))
        b3_sub = b3_rep.get("agent_subset_test", {})
        b3_footnote = {
            "pool": "1,203,690 active items (Trie)",
            "Recall@10": round(float(b3_sub.get("Recall@10", 0.0)), 4),
            "Recall@50": round(float(b3_sub.get("Recall@50", 0.0)), 4),
            "HR@50": round(float(b3_sub.get("HR@50", 0.0)), 4),
        }

    payload = {
        "protocol": "6.63M full catalog, K=50, 4K stratified Agent subset (n=4000 total / n=2052 pos / complex=891 / simple=1161)",
        "elapsed_sec": round(time.time() - t0, 2),
        "native_4k": native_table,
        "bootstrap_recall50_ours_minus_baseline": bs_r50,
        "bootstrap_hr50_ours_minus_baseline": bs_hr50,
        "bootstrap_complex_recall50_ours_minus_baseline": bs_cx_r50,
        "stress_500": stress_table,
        "footnote_b3_lcrec_1_2m": b3_footnote,
    }
    (out_dir / "recall_leaderboard.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_recall_markdown(native_table, bs_r50, bs_hr50, bs_cx_r50, stress_table, b3_footnote)
    (out_dir / "recall_leaderboard.md").write_text(md, encoding="utf-8")
    print(f"[Track 1] Wrote {out_dir / 'recall_leaderboard.md'} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
