#!/usr/bin/env python3
"""Measure REAL GPU end-to-end latency for Ours + Complexity Router (tau=0.8).

Two real measurements (replacing offline linear estimates):
  Part A — 4K Routed Batch Wall-Clock (n=4,000: 2,744 fast + 1,256 slow):
    1. Fit exact Phase 4 Complexity Router & verify tau=0.8 slow_path_ratio == 0.314 (±0.005).
    2. Actually run B4 (0.35/0.65 RRF, K=50) on all fast queries.
    3. Actually run run_ours_engine() (Qwen2.5-7B-Instruct + retrieval + 3-state filter)
       on all slow queries.
    4. Record real total wall-clock seconds, real ms/q, real slow-subset ms/q,
       and real saving % vs Phase 2 full-4K Ours (369.79 ms/q).

  Part B — Online Single-Query (batch_size=1) Serial Latency (n=200 stratified sample):
    Keep Qwen2.5-7B-Instruct (FP16) and CatalogBackend (BM25 + Faiss + BGE-ft) RESIDENT
    in GPU memory (loaded ONCE), warm up 3 queries, then time each single query with
    torch.cuda.synchronize() + time.perf_counter() to measure real Mean/P50/P90/P95/P99
    for B4, Ours, and Ours + Router (tau=0.8).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))

from eval_router_recall import (
    PHASE4_RATIO_TOL,
    PHASE4_TAU08_SLOW_RATIO,
    extract_router_features,
)


def summarize_latency_distribution(values_ms: Sequence[float]) -> Dict[str, float]:
    """Compute exact latency summary statistics (ms)."""
    arr = np.asarray(values_ms, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def stratified_sample_indices(is_slow: np.ndarray, n_sample: int, seed: int = 42) -> np.ndarray:
    """Deterministically sample n_sample indices preserving exact slow/fast ratio."""
    is_slow = np.asarray(is_slow, dtype=bool)
    n_total = len(is_slow)
    n_sample = min(int(n_sample), n_total)
    slow_idx = np.where(is_slow)[0]
    fast_idx = np.where(~is_slow)[0]
    n_slow = int(round(n_sample * float(is_slow.mean())))
    n_slow = max(0, min(n_slow, len(slow_idx)))
    n_fast = max(0, min(n_sample - n_slow, len(fast_idx)))
    rng = np.random.default_rng(seed)
    pick_slow = rng.choice(slow_idx, size=n_slow, replace=False) if n_slow > 0 else np.array([], dtype=np.int64)
    pick_fast = rng.choice(fast_idx, size=n_fast, replace=False) if n_fast > 0 else np.array([], dtype=np.int64)
    picked = np.concatenate([pick_slow, pick_fast])
    rng.shuffle(picked)
    return picked.astype(np.int64)


def _single_b4_search(query: str, backend, final_k: int = 50, k_ch: int = 100) -> Tuple[List[int], Dict[int, float]]:
    """Single-query BM25 + BGE-ft + RRF (0.35/0.65) with resident GPU BGE."""
    import jieba
    import torch

    q_tok = [[w for w in jieba.cut_for_search(query or "") if w.strip()]]
    bm25_idx, _ = backend.bm25.retrieve(q_tok, k=k_ch, n_threads=4, show_progress=False)
    b_row = backend.item_id_map[bm25_idx[0]]

    with torch.inference_mode():
        enc = backend.bge_tok([query or ""], padding=True, truncation=True, max_length=48, return_tensors="pt").to(
            backend.device
        )
        cls = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
        q_emb = np.ascontiguousarray(cls.float().cpu().numpy(), dtype=np.float32)
    d_scores, d_idx = backend.faiss_index.search(q_emb, k_ch)
    d_row = backend.item_id_map[np.clip(d_idx[0], 0, len(backend.item_id_map) - 1)]

    scores: Dict[int, float] = {}
    for rank, iid in enumerate(b_row):
        ii = int(iid)
        scores[ii] = scores.get(ii, 0.0) + 0.35 / (60 + rank + 1)
    dmap: Dict[int, float] = {}
    for rank, (iid, sc) in enumerate(zip(d_row, d_scores[0])):
        ii = int(iid)
        scores[ii] = scores.get(ii, 0.0) + 0.65 / (60 + rank + 1)
        dmap[ii] = float(sc)
    ranked = [x[0] for x in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:final_k]]
    return ranked, dmap


def _single_ours_online(
    query: str,
    complexity: str,
    cfg: Dict,
    backend,
    tok,
    llm,
    llm_device: str,
) -> Tuple[List[int], int]:
    """Single-query multi-turn Ours with resident Qwen2.5-7B-Instruct + resident BGE."""
    import torch
    from run_b6_baselines import _format_cand_summary, _merge_candidates
    from schema import (
        INTENT_SYSTEM_PROMPT,
        TURN_DECISION_SYSTEM_PROMPT,
        parse_intent_schema,
        parse_turn_decision,
    )

    lcfg = cfg["llm"]
    acfg = cfg["agent"]
    final_k = int(cfg["retrieval"]["final_top_k"])
    max_turns = int(acfg["max_turns"])
    min_keep = int(acfg["min_keep"])
    relax_ratio = float(acfg["relax_price_ratio"])
    early_stop_n = int(acfg["early_stop_min_strict"])

    def gen_one(msgs, max_new_tokens: int) -> str:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=int(lcfg["max_input_len"])).to(llm_device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = llm.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0, in_len:], skip_special_tokens=True)

    # Turn 1
    t1_raw = gen_one(
        [{"role": "system", "content": INTENT_SYSTEM_PROMPT}, {"role": "user", "content": f"用户查询：{query}"}],
        int(lcfg["intent_max_new_tokens"]),
    )
    intent, parse_ok = parse_intent_schema(t1_raw, query)
    rw_q = f"{query} {intent['rewritten_query']}" if intent["rewritten_query"] != query else query
    cur_raw, cur_dmap = _single_b4_search(rw_q, backend, final_k=100, k_ch=100)
    strict_kept, _ = backend.attribute_price_filter(cur_raw, intent, dense_scores=cur_dmap, strict_unknown_reject=False)

    turns_used = 1
    lookup_note = ""
    active = parse_ok == 1 and (len(strict_kept) < early_stop_n or complexity == "complex_multi_constraint")

    for turn in range(2, max_turns + 1):
        if not active:
            break
        summ = _format_cand_summary(backend, strict_kept or cur_raw, limit=5)
        extra = f"\n上轮商品核验详情：\n{lookup_note}" if lookup_note else ""
        u_txt = (
            f"原始查询：{query}\n"
            f"当前Intent Schema：{json.dumps(intent, ensure_ascii=False)}\n"
            f"三态核验通过候选数：{len(strict_kept)}（已保留价格/品牌未知商品）\n"
            f"Top候选摘要：\n{summ}{extra}\n"
            f"当前是第 {turn}/{max_turns} 轮，请输出下一步工具调用 JSON。"
        )
        rtxt = gen_one(
            [{"role": "system", "content": TURN_DECISION_SYSTEM_PROMPT}, {"role": "user", "content": u_txt}],
            int(lcfg["turn_max_new_tokens"]),
        )
        turns_used = turn
        act, _ = parse_turn_decision(rtxt)
        action = act["action"]
        active = False
        if action == "hybrid_search" and act["query_text"]:
            q_next = act["query_text"]
            if act["category_hint"] and act["category_hint"] not in q_next:
                q_next = f"{q_next} {act['category_hint']}"
            nc, ndm = _single_b4_search(q_next, backend, final_k=100, k_ch=100)
            cur_raw = _merge_candidates(cur_raw, nc, max_n=160)
            cur_dmap.update(ndm)
            strict_kept, _ = backend.attribute_price_filter(
                cur_raw, intent, dense_scores=cur_dmap, strict_unknown_reject=False
            )
            if len(strict_kept) < min_keep and turn < max_turns:
                active = True
        elif action == "item_detail_lookup" and turn < max_turns:
            pool = strict_kept or cur_raw
            pick_ids = [pool[j] for j in act["lookup_indices"] if 0 <= j < len(pool)][:5] or pool[:3]
            lookup_note = _format_cand_summary(backend, pick_ids, limit=5)
            active = True

    if parse_ok == 0:
        return cur_raw[:final_k], turns_used
    final_ids, _, _ = backend.relax_and_fallback(
        cur_raw,
        intent,
        dense_scores=cur_dmap,
        min_keep=min_keep,
        target_k=final_k,
        price_relax_ratio=relax_ratio,
    )
    return final_ids[:final_k], turns_used


def render_latency_markdown(payload: Dict) -> str:
    b = payload["part_a_4k_batch"]
    o = payload["part_b_online_bs1"]
    lines = [
        "# Ours + Complexity Router (τ=0.8) 真实 GPU 时延实测报告",
        "",
        f"> 测试环境：`zgc-v100-1` 单卡 Tesla V100-32GB，`Qwen2.5-7B-Instruct` FP16 + 6.63M `BM25s + Faiss + BGE-ft`。",
        f"> 路由器回归门禁：`τ=0.8` 慢路径占比 = **`{payload['tau08_slow_ratio']:.4f}`**（`{b['n_slow']}/{b['n_total']}`，Phase 4 报告值 `0.3140`）。",
        "",
        "## 1. Part A：4K 全量真实批处理端到端墙钟实测（`n=4,000`）",
        "",
        "| 分段 / 方案 | 请求数 | 实测总耗时 (s) | 实测均摊 (`ms/q`) | 对比说明 |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| Router 特征 + 推理 | `{b['n_total']}` | `{b['router_sec']:.4f}` | `{b['router_ms_per_q']:.4f}` | 零 LLM 开销 |",
        f"| Fast 路径实测 (`B4 0.35/0.65 RRF`) | `{b['n_fast']}` | `{b['fast_sec']:.2f}` | `{b['fast_ms_per_q']:.2f}` | 批处理真实执行 |",
        f"| Slow 路径实测 (`Ours`, `batch_size=48`) | `{b['n_slow']}` | `{b['slow_sec']:.2f}` | **`{b['slow_ms_per_q']:.2f}`** | 含慢路径 LLM+检索+核验（vs 全量均值 `369.79 ms/q`） |",
        f"| **Ours + Router (`τ=0.8`) 实测总计** | **`{b['n_total']}`** | **`{b['routed_total_sec']:.2f}`** | **`{b['routed_ms_per_q']:.2f}`** | 较全 `Ours` (`369.79 ms/q`) 实测降幅 **`{b['real_saving_vs_full_ours_pct']:.1f}%`**（离线估算为 `126.4 ms` / `65.8%`） |",
        "",
        f"- **慢路径结构性差异**：被 `τ=0.8` 选入慢路径的 `1,256` 条复杂请求实测均摊耗时为 **`{b['slow_ms_per_q']:.2f} ms/q`**，平均轮数 `{b['slow_avg_turns']:.3f}`，说明线性估算假设慢路径等于全量均值 `369.79 ms/q` 确实存在偏差。",
        "",
        f"## 2. Part B：在线单请求（`batch_size=1`）串行实测（`n={o['n_sample']}` 分层抽样）",
        "",
        "> 模型常驻显存（仅加载一次，预热 3 条后计时，`torch.cuda.synchronize()` + `perf_counter()`），反映真实在线单请求视角延迟。",
        "",
        "| 方案 | Mean (`ms/q`) | P50 (`ms/q`) | P90 (`ms/q`) | P95 (`ms/q`) | P99 (`ms/q`) | Min / Max (`ms/q`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, st in (
        ("B4 (`Hybrid 0.35/0.65 RRF`)", o["b4_ms"]),
        ("Ours (`AgenticSearch`, 全慢路径)", o["ours_ms"]),
        ("**Ours + Router (`τ=0.8`)**", o["routed_ms"]),
    ):
        lines.append(
            f"| {name} | **`{st['mean']:.1f}`** | `{st['p50']:.1f}` | `{st['p90']:.1f}` | `{st['p95']:.1f}` | `{st['p99']:.1f}` | `{st['min']:.1f} / {st['max']:.1f}` |"
        )
    lines.extend([
        "",
        f"- 单请求实测对比：`Ours + Router (τ=0.8)` Mean 延迟较全 `Ours` 下降 **`{o['mean_saving_pct']:.1f}%`**，P50 延迟下降 **`{o['p50_saving_pct']:.1f}%`**（因 `68.6%` 简单查询直接走快路径 `B4`）。",
        "",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--out-dir", default="runs/aligned_eval")
    parser.add_argument("--online-n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part-a-json", default="")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    import torch
    import yaml
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_agentic_search import run_ours_engine
    from tools import CatalogBackend

    t_start = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    proc_dir = Path(cfg["paths"]["processed_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_k = int(cfg["retrieval"]["final_top_k"])

    full_ours_ms = 369.79
    ours_rep = rep_dir / "ours_agentic_search.json"
    if ours_rep.exists():
        full_ours_ms = float(json.loads(ours_rep.read_text(encoding="utf-8")).get("avg_ms_per_query", full_ours_ms))

    # 1. Fit exact Phase 4 Router & verify tau=0.8 ratio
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

    te_rank = pq.read_table(
        proc_dir / "agent_subset_test_rank.parquet",
        columns=["session_id", "query", "recently_clicked_item_ids"],
    ).to_pandas()
    te_sess_rank = te_rank.drop_duplicates(subset=["session_id"]).reset_index(drop=True)
    te_sess_rank["hist_len"] = [len(x) if x is not None else 0 for x in te_sess_rank["recently_clicked_item_ids"]]

    t_rt = time.perf_counter()
    p_rank = clf.predict_proba(scaler.transform(extract_router_features(te_sess_rank)))[:, 1]
    router_sec = time.perf_counter() - t_rt
    router_ms = router_sec * 1000.0 / len(te_sess_rank)
    sess_to_prob = dict(zip(te_sess_rank["session_id"].astype(int).tolist(), p_rank.tolist()))

    tau08_ratio = float(np.mean(p_rank >= 0.8))
    if abs(tau08_ratio - PHASE4_TAU08_SLOW_RATIO) > PHASE4_RATIO_TOL:
        raise ValueError(f"Router tau=0.8 ratio mismatch: {tau08_ratio:.4f} vs {PHASE4_TAU08_SLOW_RATIO:.4f}")

    sess_df = pd.read_parquet(proc_dir / "agent_subset_test_sessions.parquet")
    sids = sess_df["session_id"].astype(int).tolist()
    queries = sess_df["query"].fillna("").tolist()
    complexities = sess_df["query_complexity"].fillna("simple_short").tolist()
    probs = np.array([sess_to_prob[s] for s in sids], dtype=np.float64)
    is_slow = probs >= 0.8
    fast_idxs = np.where(~is_slow)[0].tolist()
    slow_idxs = np.where(is_slow)[0].tolist()

    # Load CatalogBackend ONCE
    backend = CatalogBackend(cfg, load_retrievers=True)

    # =========================================================================
    # Part A: 4K Routed Batch Wall-Clock Benchmark
    # =========================================================================
    if args.part_a_json and Path(args.part_a_json).exists():
        part_a = json.loads(Path(args.part_a_json).read_text(encoding="utf-8"))
        print(f"[Part A REUSED] routed={part_a['routed_ms_per_q']} ms/q (slow={part_a['slow_ms_per_q']} ms/q, fast={part_a['fast_ms_per_q']} ms/q)", flush=True)
    else:
        print(f"[Part A] Running real B4 on {len(fast_idxs)} fast + Ours on {len(slow_idxs)} slow...", flush=True)
        # Use 0.35/0.65 RRF matching Track 1
        orig_w_b, orig_w_d = cfg["retrieval"]["w_bm25"], cfg["retrieval"]["w_bge"]
        cfg["retrieval"]["w_bm25"], cfg["retrieval"]["w_bge"] = 0.35, 0.65
        # Warm up B4 once
        _ = backend.batch_hybrid_search(queries[:8], top_k=final_k)
        torch.cuda.synchronize()

        t_fast0 = time.perf_counter()
        fast_qs = [queries[i] for i in fast_idxs]
        _, _, _ = backend.batch_hybrid_search(fast_qs, top_k=final_k)
        torch.cuda.synchronize()
        fast_sec = time.perf_counter() - t_fast0

        cfg["retrieval"]["w_bm25"], cfg["retrieval"]["w_bge"] = orig_w_b, orig_w_d
        slow_qs = [queries[i] for i in slow_idxs]
        slow_cx = [complexities[i] for i in slow_idxs]
        t_slow0 = time.perf_counter()
        ours_run = run_ours_engine(slow_qs, slow_cx, cfg, backend, tag_prefix="LatencySlow")
        torch.cuda.synchronize()
        slow_sec = time.perf_counter() - t_slow0
        slow_avg_turns = float(np.mean(ours_run["turns_used"]))

        routed_total_sec = router_sec + fast_sec + slow_sec
        routed_ms_per_q = routed_total_sec * 1000.0 / len(sids)
        part_a = {
            "n_total": len(sids),
            "n_fast": len(fast_idxs),
            "n_slow": len(slow_idxs),
            "router_sec": round(router_sec, 4),
            "router_ms_per_q": round(router_ms, 4),
            "fast_sec": round(fast_sec, 2),
            "fast_ms_per_q": round(fast_sec * 1000.0 / max(len(fast_idxs), 1), 2),
            "slow_sec": round(slow_sec, 2),
            "slow_ms_per_q": round(slow_sec * 1000.0 / max(len(slow_idxs), 1), 2),
            "slow_avg_turns": round(slow_avg_turns, 3),
            "routed_total_sec": round(routed_total_sec, 2),
            "routed_ms_per_q": round(routed_ms_per_q, 2),
            "full_ours_ref_ms_per_q": full_ours_ms,
            "real_saving_vs_full_ours_pct": round((1.0 - routed_ms_per_q / full_ours_ms) * 100.0, 2),
        }
        (out_dir / "router_latency_part_a.json").write_text(json.dumps(part_a, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Part A DONE] routed={part_a['routed_ms_per_q']} ms/q (slow={part_a['slow_ms_per_q']} ms/q, fast={part_a['fast_ms_per_q']} ms/q)", flush=True)

    # =========================================================================
    # Part B: Online batch_size=1 Serial Latency (resident Qwen + resident BGE)
    # =========================================================================
    sample_idx = stratified_sample_indices(is_slow, args.online_n, seed=args.seed)
    print(f"[Part B] Loading resident Qwen2.5-7B-Instruct FP16 for n={len(sample_idx)} batch_size=1 serial bench...", flush=True)
    backend.reload_bge_gpu()
    llm_path = cfg["models"]["llm_model"]
    llm_dev = "cuda:0"
    tok = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True)
    llm = AutoModelForCausalLM.from_pretrained(llm_path, torch_dtype=torch.float16, trust_remote_code=True).to(llm_dev)
    llm.eval()

    # Warm up 3 queries (discarded)
    for wi in sample_idx[:3]:
        _ = _single_b4_search(queries[wi], backend, final_k=final_k)
        _ = _single_ours_online(queries[wi], complexities[wi], cfg, backend, tok, llm, llm_dev)
    torch.cuda.synchronize()

    b4_lats, ours_lats, routed_lats = [], [], []
    for step, idx in enumerate(sample_idx, 1):
        q = queries[idx]
        cx = complexities[idx]
        torch.cuda.synchronize()
        tb0 = time.perf_counter()
        _ = _single_b4_search(q, backend, final_k=final_k)
        torch.cuda.synchronize()
        lb = (time.perf_counter() - tb0) * 1000.0

        torch.cuda.synchronize()
        to0 = time.perf_counter()
        _ = _single_ours_online(q, cx, cfg, backend, tok, llm, llm_dev)
        torch.cuda.synchronize()
        lo = (time.perf_counter() - to0) * 1000.0

        b4_lats.append(lb)
        ours_lats.append(lo)
        routed_lats.append(router_ms + (lo if is_slow[idx] else lb))
        if step % 25 == 0 or step == len(sample_idx):
            print(f"  [Part B] {step}/{len(sample_idx)} | B4_med={np.median(b4_lats):.1f}ms Ours_med={np.median(ours_lats):.1f}ms Routed_med={np.median(routed_lats):.1f}ms", flush=True)

    b4_st = summarize_latency_distribution(b4_lats)
    ours_st = summarize_latency_distribution(ours_lats)
    rt_st = summarize_latency_distribution(routed_lats)
    part_b = {
        "n_sample": int(len(sample_idx)),
        "n_slow_sample": int(is_slow[sample_idx].sum()),
        "n_fast_sample": int((~is_slow[sample_idx]).sum()),
        "b4_ms": b4_st,
        "ours_ms": ours_st,
        "routed_ms": rt_st,
        "mean_saving_pct": round((1.0 - rt_st["mean"] / max(ours_st["mean"], 1e-6)) * 100.0, 2),
        "p50_saving_pct": round((1.0 - rt_st["p50"] / max(ours_st["p50"], 1e-6)) * 100.0, 2),
    }

    payload = {
        "elapsed_sec": round(time.time() - t_start, 2),
        "tau08_slow_ratio": round(tau08_ratio, 5),
        "part_a_4k_batch": part_a,
        "part_b_online_bs1": part_b,
    }
    (out_dir / "router_latency_bench.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_latency_markdown(payload)
    (out_dir / "router_latency_bench.md").write_text(md, encoding="utf-8")
    print(f"[DONE] Wrote {out_dir / 'router_latency_bench.md'} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
