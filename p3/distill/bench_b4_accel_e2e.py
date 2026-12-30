#!/usr/bin/env python3
"""Phase 8 Stage 0 (P0): B4 retrieval BS=1 breakdown, PyTorch-GPU IVF4096-FP16 acceleration,
parallel BM25s || GPU-Dense, Train-Only hot-query B4 candidate cache, and TRUE chained BS=1 E2E benchmark.

Note: Server p6_overlay ships faiss-cpu 1.10.0 (has_gpu=False). We avoid reinstalling faiss-gpu
and instead extract exact IVF4096 centroids + inverted list IDs from faiss_bge_ft_ivf4096_flat.index
and pack data/indices/bge_ft_fp16.npy (9.5 GB) into a contiguous FP16 GPU tensor (~9.5 GB VRAM).
"""
import argparse
import concurrent.futures
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import jieba
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/distill"))
sys.path.insert(0, str(ROOT / "p3/ranking"))

from intent_cache import TrainOnlyIntentCache
from router_pipeline import fit_train_only_router
from tools import CatalogBackend
from vllm_runner import summarize_latencies

jieba.setLogLevel(60)


def normalize_q(q: str) -> str:
    return " ".join(str(q or "").strip().lower().split())


class PyTorchGPUIVFIndex:
    """Exact PyTorch-GPU FP16 replica of faiss IndexIVFFlat (METRIC_INNER_PRODUCT).

    Extracts exact coarse centroids and inverted list assignments from the existing CPU
    Faiss index, then stores vectors reordered by inverted list on GPU in FP16 (~9.5 GB VRAM).
    """

    def __init__(self, faiss_index_path: Path, vecs_fp16_path: Path, device: str = "cuda:0"):
        t0 = time.time()
        self.device = torch.device(device)
        cpu_idx = faiss.read_index(str(faiss_index_path))
        if cpu_idx.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError(f"Expected METRIC_INNER_PRODUCT (0), got {cpu_idx.metric_type}")
        ivf = faiss.extract_index_ivf(cpu_idx)
        self.nlist = int(ivf.nlist)
        self.d = int(cpu_idx.d)
        self.ntotal = int(cpu_idx.ntotal)

        self.quantizer_metric = int(cpu_idx.quantizer.metric_type)
        centroids = np.empty((self.nlist, self.d), dtype=np.float32)
        cpu_idx.quantizer.reconstruct_n(0, self.nlist, centroids)
        self.centroids = torch.from_numpy(centroids).to(self.device, dtype=torch.float32).contiguous()
        self.centroid_norm_sq = (self.centroids ** 2).sum(dim=1)
        print(f"[GPU-IVF] quantizer_metric={self.quantizer_metric} (0=IP, 1=L2)", flush=True)

        invlists = ivf.invlists
        list_ids = []
        offsets = [0]
        for l in range(self.nlist):
            ls = int(invlists.list_size(l))
            if ls > 0:
                ptr = invlists.get_ids(l)
                ids = faiss.rev_swig_ptr(ptr, ls).copy()
                list_ids.append(ids)
                offsets.append(offsets[-1] + ls)
            else:
                list_ids.append(np.empty(0, dtype=np.int64))
                offsets.append(offsets[-1])
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.total_indexed = int(self.offsets[-1])
        if self.total_indexed != self.ntotal:
            raise ValueError(f"invlists total {self.total_indexed} != ntotal {self.ntotal}")

        # Free the 20 GB CPU Faiss index BEFORE loading bge_ft_fp16.npy mmap
        del invlists, ivf, cpu_idx
        gc.collect()

        ordered_idx = np.concatenate(list_ids, axis=0).astype(np.int64)
        del list_ids
        gc.collect()

        print(f"[GPU-IVF] Extracted {self.nlist} lists ({self.total_indexed:,} ids) in {time.time()-t0:.1f}s; loading fp16 vecs sequentially...", flush=True)
        vecs = np.load(str(vecs_fp16_path))
        print(f"[GPU-IVF] Loaded {vecs.shape} ({vecs.dtype}) in {time.time()-t0:.1f}s; packing onto GPU...", flush=True)
        self.ordered_vecs = torch.empty((self.total_indexed, self.d), dtype=torch.float16, device=self.device)
        chunk = 262144
        for s in range(0, self.total_indexed, chunk):
            e = min(s + chunk, self.total_indexed)
            blk = vecs[ordered_idx[s:e]]
            self.ordered_vecs[s:e].copy_(torch.from_numpy(blk), non_blocking=False)
        del vecs
        self.ordered_item_idx = ordered_idx  # CPU int64 mapping back to item_id_map index
        torch.cuda.synchronize(self.device)
        self.vram_gib = float(torch.cuda.memory_allocated(self.device) / 2**30)
        print(
            f"[GPU-IVF] Built nlist={self.nlist} ntotal={self.ntotal:,} in {time.time()-t0:.1f}s "
            f"(VRAM alloc={self.vram_gib:.2f} GiB)",
            flush=True,
        )

    @torch.inference_mode()
    def search_single(self, q_fp16: torch.Tensor, k: int = 100, nprobe: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """q_fp16: [1, d] or [d] float16 tensor on self.device."""
        q = q_fp16.view(1, self.d)
        if self.quantizer_metric == faiss.METRIC_L2:
            c_scores = 2.0 * torch.matmul(q.float(), self.centroids.t())[0] - self.centroid_norm_sq
        else:
            c_scores = torch.matmul(q.float(), self.centroids.t())[0]
        top_lists = torch.topk(c_scores, nprobe).indices.cpu().numpy()
        starts = self.offsets[top_lists]
        ends = self.offsets[top_lists + 1]
        # Gather contiguous slices
        vec_parts = []
        idx_parts = []
        for s, e in zip(starts, ends):
            if e > s:
                vec_parts.append(self.ordered_vecs[s:e])
                idx_parts.append((s, e))
        cand_vecs = torch.cat(vec_parts, dim=0)
        scores = torch.matmul(cand_vecs, q.view(self.d))
        kk = min(k, scores.numel())
        vals, rel_idx = torch.topk(scores, kk)
        vals_np = vals.float().cpu().numpy()
        rel_np = rel_idx.cpu().numpy()
        # Map relative pos back to original item row index
        lengths = np.array([e - s for s, e in idx_parts], dtype=np.int64)
        cum = np.cumsum(lengths)
        s_arr = np.array([s for s, _ in idx_parts], dtype=np.int64)
        bucket = np.searchsorted(cum, rel_np, side="right")
        base_cum = np.where(bucket == 0, 0, cum[np.maximum(bucket - 1, 0)])
        global_pos = s_arr[bucket] + (rel_np - base_cum)
        return vals_np, self.ordered_item_idx[global_pos]

    @torch.inference_mode()
    def search_batch(self, q_fp16_b: torch.Tensor, k: int = 100, nprobe: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Exact per-query loop over GPU-IVF (fast for 4K queries in a few seconds)."""
        n = q_fp16_b.shape[0]
        out_sc = np.empty((n, k), dtype=np.float32)
        out_id = np.empty((n, k), dtype=np.int64)
        for i in range(n):
            sc, ii = self.search_single(q_fp16_b[i : i + 1], k=k, nprobe=nprobe)
            out_sc[i, : len(sc)] = sc
            out_id[i, : len(ii)] = ii
        return out_sc, out_id


def rrf_fuse(b_row, d_row, d_sc, k_rrf: int, w_bm25: float, w_bge: float, top_k: int):
    scores: Dict[int, float] = {}
    for rank, iid in enumerate(b_row):
        ii = int(iid)
        scores[ii] = scores.get(ii, 0.0) + w_bm25 / (k_rrf + rank + 1)
    dmap: Dict[int, float] = {}
    for rank, (iid, sc) in enumerate(zip(d_row, d_sc)):
        ii = int(iid)
        scores[ii] = scores.get(ii, 0.0) + w_bge / (k_rrf + rank + 1)
        dmap[ii] = float(sc)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [x[0] for x in ranked], dmap


def eval_recall(preds: List[List[int]], pos_sets: List[set], ks=(10, 50)) -> Dict[str, float]:
    out = {}
    for k in ks:
        rs, hrs = [], []
        for cands, pos in zip(preds, pos_sets):
            if not pos:
                continue
            hit = sum(1 for x in cands[:k] if int(x) in pos)
            rs.append(hit / len(pos))
            hrs.append(1.0 if hit > 0 else 0.0)
        out[f"Recall@{k}"] = round(float(np.mean(rs)), 5)
        out[f"HR@{k}"] = round(float(np.mean(hrs)), 5)
    return out


def encode_bge(backend: CatalogBackend, queries: List[str], batch_size: int = 256) -> torch.Tensor:
    parts = []
    with torch.inference_mode():
        for s in range(0, len(queries), batch_size):
            enc = backend.bge_tok(
                queries[s : s + batch_size],
                padding=True,
                truncation=True,
                max_length=48,
                return_tensors="pt",
            ).to(backend.device)
            cls = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            parts.append(cls.to(torch.float16))
    return torch.cat(parts, dim=0).contiguous()


def build_train_only_b4_cache(
    train_parquet: Path,
    test_sessions_df: pd.DataFrame,
    backend: CatalogBackend,
    gpu_ivf: PyTorchGPUIVFIndex,
    nprobe: int,
    rcfg: Dict,
    min_freq: int = 1,
    max_qs: int = 0,
) -> Tuple[Dict[str, Tuple[List[int], Dict[int, float]]], Dict]:
    """Strictly fit hot-query B4 candidate cache on train split only (time_index <= q0.9)."""
    t0 = time.time()
    tr_df = pd.read_parquet(train_parquet, columns=["session_id", "time_index", "query"])
    cut = float(tr_df["time_index"].quantile(0.9))
    tr_sess = tr_df.drop_duplicates(subset=["session_id"])
    tr_sess = tr_sess[tr_sess["time_index"] <= cut]
    test_sids = set(test_sessions_df["session_id"].astype(int).tolist())
    overlap = len(set(tr_sess["session_id"].astype(int).tolist()) & test_sids)
    assert overlap == 0, f"Leakage detected: {overlap} train/test session overlap"

    counts = tr_sess["query"].fillna("").map(normalize_q).value_counts()
    hot_qs = [q for q, c in counts.items() if q and int(c) >= min_freq]
    if max_qs > 0:
        hot_qs = hot_qs[:max_qs]

    k_ch = int(rcfg["top_k_per_channel"])
    rrf_k = int(rcfg["rrf_k"])
    w_bm25 = float(rcfg["w_bm25"])
    w_bge = float(rcfg["w_bge"])

    q_toks = [[w for w in jieba.cut_for_search(q) if w.strip()] for q in hot_qs]
    bm25_idx, _ = backend.bm25.retrieve(q_toks, k=k_ch, n_threads=16, show_progress=False)
    bm25_ids = backend.item_id_map[bm25_idx]

    q_embs = encode_bge(backend, hot_qs, batch_size=512)
    d_sc, d_idx = gpu_ivf.search_batch(q_embs, k=k_ch, nprobe=nprobe)
    d_ids = backend.item_id_map[np.clip(d_idx, 0, len(backend.item_id_map) - 1)]

    cache: Dict[str, Tuple[List[int], Dict[int, float]]] = {}
    for q, b_r, d_r, d_s in zip(hot_qs, bm25_ids, d_ids, d_sc):
        cache[q] = rrf_fuse(b_r, d_r, d_s, rrf_k, w_bm25, w_bge, top_k=100)

    test_qs_norm = test_sessions_df["query"].fillna("").map(normalize_q).tolist()
    hits = sum(1 for q in test_qs_norm if q in cache)
    meta = {
        "source_train_sessions": int(len(tr_sess)),
        "overlap_with_test_sessions": int(overlap),
        "min_freq": int(min_freq),
        "cached_queries": int(len(cache)),
        "test_queries": int(len(test_qs_norm)),
        "test_hits": int(hits),
        "test_hit_rate": round(float(hits / max(len(test_qs_norm), 1)), 5),
        "build_sec": round(time.time() - t0, 2),
    }
    print(f"[B4 Cache] {meta}", flush=True)
    return cache, meta


def write_md(res: Dict, out_path: Path):
    bd = res["baseline_breakdown_bs1"]
    orig_off = res.get("orig_tools_offload_bs1", {})
    bm_sw = res.get("bm25_nthreads_sweep", {})
    lines = [
        "# Phase 8 P0：`B4` 检索层 `BS=1` 拆解、PyTorch-GPU IVF 加速与真实串联端到端时延",
        "",
        f"> 原生 `tools.py`（每次请求 CPU↔GPU 搬运 BGE）`BS=1`：`mean={orig_off.get('mean_ms', 0):.2f} ms` / `p50={orig_off.get('p50_ms', 0):.2f} ms` / `p95={orig_off.get('p95_ms', 0):.2f} ms`。",
        f"> `BM25s` `BS=1` 线程数扫描：" + "，".join(f"`{k}` `mean={v['mean_ms']:.2f} ms`" for k, v in bm_sw.items()) + f"（选用 `n_threads={res.get('best_bm25_nthreads', 1)}`）。",
        "",
        f"> 设备：`{res['device']}` | 评测样本：`n_bs1={res['n_bs1']}`（`warmup={res['warmup']}`）、全量召回 `n={res['n_full']}`。",
        "> 注：服务器为 `faiss-cpu 1.10.0`，采用无额外依赖的 **PyTorch-GPU IVF4096-FP16**（直接读取现有 Faiss 倒排表与 `bge_ft_fp16.npy`）。",
        "",
        "## 一、`Opt-0` 原生 `B4` 检索 `BS=1` 耗时拆解",
        "",
        "| 子阶段 | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 占比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot = bd["total"]["mean_ms"]
    for k, label in (
        ("jieba", "`jieba` 分词"),
        ("bm25", "`BM25s` 检索"),
        ("bge_encode", "`BGE-ft` FP16 GPU 编码"),
        ("faiss_cpu", "`Faiss CPU IVF4096` (`nprobe=32`)"),
        ("rrf", "`RRF` 融合"),
        ("total", "**合计 (`Opt-0b`, BGE常驻)**"),
    ):
        st = bd[k]
        pct = st["mean_ms"] / tot * 100.0 if tot > 0 else 0.0
        lines.append(f"| {label} | {st['mean_ms']:.2f} | {st['p50_ms']:.2f} | {st['p95_ms']:.2f} | {st['p99_ms']:.2f} | {pct:.1f}% |")

    lines += [
        "",
        "## 二、检索层阶梯加速消融（`BS=1` 时延 + 全量召回）",
        "",
        "| 方案 | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | `Recall@50` | `HR@50` | `ΔR@50 vs Opt-0` | 加速比 |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    r0_ms = res["ladder"]["Opt-0_orig_tools_offload"]["latency"]["mean_ms"]
    r0_r50 = res["ladder"]["Opt-0_orig_tools_offload"]["recall"]["Recall@50"]
    for k, item in res["ladder"].items():
        lat = item["latency"]
        rc = item["recall"]
        lines.append(
            f"| `{k}` | {lat['mean_ms']:.2f} | {lat['p50_ms']:.2f} | {lat['p95_ms']:.2f} | {lat['p99_ms']:.2f} | "
            f"`{rc['Recall@50']:.5f}` | `{rc['HR@50']:.5f}` | `{rc['Recall@50']-r0_r50:+.5f}` | `{r0_ms/max(lat['mean_ms'],1e-6):.2f}×` |"
        )

    if "e2e_chained_bs1" in res:
        e2e = res["e2e_chained_bs1"]
        lines += [
            "",
            "## 三、真实串联 `BS=1` 全链路端到端实测（`Router τ=0.8 → IntentCache → [vLLM 1.5B_c] → Opt-4 B4 → Filter/Relax → D7 PLE`）",
            "",
            f"- **峰值 VRAM**：`{e2e['peak_vram_gib']:.2f} GiB`（`vLLM gpu_memory_utilization={e2e['vllm_mem_util']}`）",
            f"- **B4 缓存命中率（Train-Only `min_freq=1`）**：`{res['b4_cache_meta']['test_hit_rate']*100:.2f}%`（`{res['b4_cache_meta']['test_hits']}/{res['b4_cache_meta']['test_queries']}`）",
            "",
            "| 路径 / 汇总 | n | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rk in ("all", "fast", "cache_hit", "llm_miss"):
            if rk in e2e["latency_by_route"]:
                st = e2e["latency_by_route"][rk]
                lines.append(f"| `{rk}` | {st['n']} | {st['mean_ms']:.2f} | {st['p50_ms']:.2f} | {st['p95_ms']:.2f} | {st['p99_ms']:.2f} |")
        if "full_4k_recall" in e2e:
            fr = e2e["full_4k_recall"]
            lines.append("")
            lines.append(f"- **全量 4K 串联质量**：`Recall@50 = {fr['Recall@50']:.5f}`, `HR@50 = {fr['HR@50']:.5f}`, `Recall@10 = {fr['Recall@10']:.5f}`, `HR@10 = {fr['HR@10']:.5f}`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/phase8_supplement")
    parser.add_argument("--online-n", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--skip-e2e", action="store_true")
    parser.add_argument("--vllm-mem-util", type=float, default=0.65)
    parser.add_argument("--best-nprobe", type=int, default=32)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    phase2_cfg = yaml.safe_load((ROOT / "p3/configs/phase2.yaml").read_text(encoding="utf-8"))
    rcfg = phase2_cfg["retrieval"]
    k_ch = int(rcfg["top_k_per_channel"])
    rrf_k = int(rcfg["rrf_k"])
    w_bm25 = float(rcfg["w_bm25"])
    w_bge = float(rcfg["w_bge"])

    df_test = pd.read_parquet(ROOT / "data/processed/agent_subset_test_sessions.parquet")
    if args.smoke > 0:
        df_test_eval = df_test.iloc[: args.smoke].reset_index(drop=True)
        n_bs1 = min(20, args.smoke)
        n_warm = min(5, max(1, args.smoke // 4))
    else:
        df_test_eval = df_test
        n_bs1 = args.online_n
        n_warm = args.warmup

    queries_all = df_test_eval["query"].fillna("").tolist()
    pos_sets = [set(int(x) for x in arr) if arr is not None else set() for arr in df_test_eval["clicked_item_ids"].tolist()]
    n_stream = min(n_bs1 + n_warm, len(queries_all))

    backend = CatalogBackend(phase2_cfg, load_retrievers=True)

    # 0. Exact unmodified tools.py BS=1 baseline (includes reload_bge_gpu + unload_bge_gpu every request!)
    print("\n[P0] Step 0: Exact tools.py B4 BS=1 baseline (with CPU<->GPU BGE offload)...", flush=True)
    lat_orig = []
    for i in range(n_stream):
        t0 = time.perf_counter()
        _ = backend.batch_hybrid_search([queries_all[i]], top_k=100)
        torch.cuda.synchronize()
        if i >= n_warm:
            lat_orig.append((time.perf_counter() - t0) * 1000.0)
    orig_b4_stats = summarize_latencies(lat_orig)
    print(f"[Opt-0_orig_tools_offload] mean={orig_b4_stats['mean_ms']:.2f}ms p50={orig_b4_stats['p50_ms']:.2f}ms p95={orig_b4_stats['p95_ms']:.2f}ms", flush=True)

    backend.reload_bge_gpu()

    # 0b. Benchmark BM25s n_threads=1 vs 16 on BS=1
    bm_nt_stats = {}
    for nt in (16, 4, 1):
        ts_bm = []
        for i in range(n_stream):
            toks = [[w for w in jieba.cut_for_search(queries_all[i] or "") if w.strip()]]
            t0 = time.perf_counter()
            _ = backend.bm25.retrieve(toks, k=k_ch, n_threads=nt, show_progress=False)
            if i >= n_warm:
                ts_bm.append((time.perf_counter() - t0) * 1000.0)
        bm_nt_stats[f"n_threads={nt}"] = summarize_latencies(ts_bm)
        st_nt = bm_nt_stats[f"n_threads={nt}"]
        print(f"[BM25 BS=1 n_threads={nt}] mean={st_nt['mean_ms']:.2f}ms p95={st_nt['p95_ms']:.2f}ms", flush=True)
    best_bm_nt = min((16, 4, 1), key=lambda nt: bm_nt_stats[f"n_threads={nt}"]["mean_ms"])
    print(f"[P0] Selected best BM25s BS=1 n_threads={best_bm_nt}", flush=True)

    # 1. Baseline BS=1 exact breakdown (Opt-0, CPU Faiss nprobe=32)
    print("\n[P0] Step 1: Baseline B4 BS=1 breakdown (CPU Faiss nprobe=32)...", flush=True)
    backend.faiss_index.nprobe = 32
    t_jb, t_bm, t_bg, t_fa, t_rr, t_tot = [], [], [], [], [], []
    for i in range(n_stream):
        q = queries_all[i]
        ts0 = time.perf_counter()
        toks = [[w for w in jieba.cut_for_search(q or "") if w.strip()]]
        ts1 = time.perf_counter()
        bi, _ = backend.bm25.retrieve(toks, k=k_ch, n_threads=16, show_progress=False)
        b_ids = backend.item_id_map[bi[0]]
        ts2 = time.perf_counter()
        with torch.inference_mode():
            enc = backend.bge_tok([q], padding=True, truncation=True, max_length=48, return_tensors="pt").to(backend.device)
            cls = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_np = np.ascontiguousarray(cls.float().cpu().numpy(), dtype=np.float32)
        torch.cuda.synchronize()
        ts3 = time.perf_counter()
        d_sc, d_ix = backend.faiss_index.search(q_np, k_ch)
        d_ids = backend.item_id_map[np.clip(d_ix[0], 0, len(backend.item_id_map) - 1)]
        ts4 = time.perf_counter()
        _ = rrf_fuse(b_ids, d_ids, d_sc[0], rrf_k, w_bm25, w_bge, top_k=100)
        ts5 = time.perf_counter()
        if i >= n_warm:
            t_jb.append((ts1 - ts0) * 1000.0)
            t_bm.append((ts2 - ts1) * 1000.0)
            t_bg.append((ts3 - ts2) * 1000.0)
            t_fa.append((ts4 - ts3) * 1000.0)
            t_rr.append((ts5 - ts4) * 1000.0)
            t_tot.append((ts5 - ts0) * 1000.0)

    breakdown = {
        "jieba": summarize_latencies(t_jb),
        "bm25": summarize_latencies(t_bm),
        "bge_encode": summarize_latencies(t_bg),
        "faiss_cpu": summarize_latencies(t_fa),
        "rrf": summarize_latencies(t_rr),
        "total": summarize_latencies(t_tot),
    }
    print(f"[P0] Breakdown mean(ms): total={breakdown['total']['mean_ms']:.2f}, jieba={breakdown['jieba']['mean_ms']:.2f}, "
          f"bm25={breakdown['bm25']['mean_ms']:.2f}, bge={breakdown['bge_encode']['mean_ms']:.2f}, "
          f"faiss_cpu={breakdown['faiss_cpu']['mean_ms']:.2f}, rrf={breakdown['rrf']['mean_ms']:.2f}", flush=True)

    # Precompute BM25 & BGE embeddings for full recall evals
    q_toks_all = [[w for w in jieba.cut_for_search(q or "") if w.strip()] for q in queries_all]
    bm25_idx_all, _ = backend.bm25.retrieve(q_toks_all, k=k_ch, n_threads=16, show_progress=False)
    bm25_ids_all = backend.item_id_map[bm25_idx_all]
    q_embs_fp16_all = encode_bge(backend, queries_all, batch_size=512)
    q_embs_fp32_all = q_embs_fp16_all.float().cpu().numpy()

    # 2. CPU Faiss nprobe sweep (Opt-0 & Opt-1)
    ladder = {}
    cpu_top100_np32 = None
    np_list = [32, 16, 8, 4] if args.smoke == 0 else [32, 8]
    for npr in np_list:
        backend.faiss_index.nprobe = npr
        lat_l = []
        for i in range(n_stream):
            q = queries_all[i]
            t0 = time.perf_counter()
            toks = [[w for w in jieba.cut_for_search(q or "") if w.strip()]]
            bi, _ = backend.bm25.retrieve(toks, k=k_ch, n_threads=best_bm_nt, show_progress=False)
            b_ids = backend.item_id_map[bi[0]]
            with torch.inference_mode():
                enc = backend.bge_tok([q], padding=True, truncation=True, max_length=48, return_tensors="pt").to(backend.device)
                cls = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
                q_np = np.ascontiguousarray(cls.float().cpu().numpy(), dtype=np.float32)
            d_sc, d_ix = backend.faiss_index.search(q_np, k_ch)
            d_ids = backend.item_id_map[np.clip(d_ix[0], 0, len(backend.item_id_map) - 1)]
            _ = rrf_fuse(b_ids, d_ids, d_sc[0], rrf_k, w_bm25, w_bge, top_k=100)
            torch.cuda.synchronize()
            if i >= n_warm:
                lat_l.append((time.perf_counter() - t0) * 1000.0)
        d_sc_a, d_ix_a = backend.faiss_index.search(np.ascontiguousarray(q_embs_fp32_all), k_ch)
        d_ids_a = backend.item_id_map[np.clip(d_ix_a, 0, len(backend.item_id_map) - 1)]
        if npr == 32:
            cpu_top100_np32 = d_ids_a
        preds = [rrf_fuse(bm25_ids_all[j], d_ids_a[j], d_sc_a[j], rrf_k, w_bm25, w_bge, 50)[0] for j in range(len(queries_all))]
        rc = eval_recall(preds, pos_sets)
        key = "Opt-0b_resident_cpu_np32" if npr == 32 else f"Opt-1_cpu_np{npr}"
        if npr == 32:
            ladder["Opt-0_orig_tools_offload"] = {"latency": orig_b4_stats, "recall": rc}
        ladder[key] = {"latency": summarize_latencies(lat_l), "recall": rc}
        print(f"[{key}] mean={ladder[key]['latency']['mean_ms']:.2f}ms R@50={rc['Recall@50']:.5f} HR@50={rc['HR@50']:.5f}", flush=True)

    # Free CPU Faiss index cleanly before allocating GPU IVF
    del backend.faiss_index
    backend.faiss_index = None
    gc.collect()

    # 3. PyTorch-GPU IVF4096-FP16 (Opt-2)
    idx_dir = ROOT / phase2_cfg["paths"]["indices_dir"]
    gpu_ivf = PyTorchGPUIVFIndex(
        idx_dir / f"faiss_bge_ft_ivf{int(rcfg['faiss_nlist'])}_flat.index",
        idx_dir / "bge_ft_fp16.npy",
        device="cuda:0",
    )

    gpu_np32_overlap = None
    gpu_np_list = [32, 16, 8] if args.smoke == 0 else [32]
    for npr in gpu_np_list:
        lat_l = []
        for i in range(n_stream):
            q = queries_all[i]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            toks = [[w for w in jieba.cut_for_search(q or "") if w.strip()]]
            bi, _ = backend.bm25.retrieve(toks, k=k_ch, n_threads=best_bm_nt, show_progress=False)
            b_ids = backend.item_id_map[bi[0]]
            with torch.inference_mode():
                enc = backend.bge_tok([q], padding=True, truncation=True, max_length=48, return_tensors="pt").to(backend.device)
                q_t = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1).to(torch.float16)
                d_sc, d_ix = gpu_ivf.search_single(q_t, k=k_ch, nprobe=npr)
            d_ids = backend.item_id_map[np.clip(d_ix, 0, len(backend.item_id_map) - 1)]
            _ = rrf_fuse(b_ids, d_ids, d_sc, rrf_k, w_bm25, w_bge, top_k=100)
            torch.cuda.synchronize()
            if i >= n_warm:
                lat_l.append((time.perf_counter() - t0) * 1000.0)
        d_sc_a, d_ix_a = gpu_ivf.search_batch(q_embs_fp16_all, k=k_ch, nprobe=npr)
        d_ids_a = backend.item_id_map[np.clip(d_ix_a, 0, len(backend.item_id_map) - 1)]
        if npr == 32 and cpu_top100_np32 is not None:
            ovs = [len(set(cpu_top100_np32[j].tolist()) & set(d_ids_a[j].tolist())) / 100.0 for j in range(len(queries_all))]
            gpu_np32_overlap = float(np.mean(ovs))
            print(f"[EQUIVALENCE GATE] GPU-IVF vs CPU-Faiss nprobe=32 Top-100 overlap = {gpu_np32_overlap:.5f}", flush=True)
        preds = [rrf_fuse(bm25_ids_all[j], d_ids_a[j], d_sc_a[j], rrf_k, w_bm25, w_bge, 50)[0] for j in range(len(queries_all))]
        rc = eval_recall(preds, pos_sets)
        key = f"Opt-2_gpu_ivf_np{npr}"
        ladder[key] = {"latency": summarize_latencies(lat_l), "recall": rc}
        if npr == 32 and gpu_np32_overlap is not None:
            ladder[key]["top100_overlap_vs_cpu"] = round(gpu_np32_overlap, 5)
        print(f"[{key}] mean={ladder[key]['latency']['mean_ms']:.2f}ms R@50={rc['Recall@50']:.5f} HR@50={rc['HR@50']:.5f}", flush=True)

    # Hard equivalence gate at nprobe=32
    r0_r50 = ladder["Opt-0_orig_tools_offload"]["recall"]["Recall@50"]
    g32_r50 = ladder["Opt-2_gpu_ivf_np32"]["recall"]["Recall@50"]
    if gpu_np32_overlap is not None and gpu_np32_overlap < 0.98:
        raise RuntimeError(f"GPU-IVF equivalence gate failed: overlap={gpu_np32_overlap:.5f} < 0.98")
    if args.smoke == 0 and abs(g32_r50 - r0_r50) >= 0.002:
        raise RuntimeError(f"GPU-IVF recall gate failed: |{g32_r50} - {r0_r50}| >= 0.002")

    # Select best lossless nprobe
    best_npr = args.best_nprobe
    for npr in (8, 16, 32):
        k = f"Opt-2_gpu_ivf_np{npr}"
        if k in ladder and (ladder[k]["recall"]["Recall@50"] - r0_r50) >= -0.001:
            best_npr = npr
            break
    print(f"[P0] Selected best lossless GPU-IVF nprobe={best_npr}", flush=True)

    # 4. Opt-3: Parallel BM25s || GPU-Dense
    def bm25_branch(q: str):
        toks = [[w for w in jieba.cut_for_search(q or "") if w.strip()]]
        bi, _ = backend.bm25.retrieve(toks, k=k_ch, n_threads=best_bm_nt, show_progress=False)
        return backend.item_id_map[bi[0]]

    def dense_branch(q: str):
        with torch.inference_mode():
            enc = backend.bge_tok([q], padding=True, truncation=True, max_length=48, return_tensors="pt").to(backend.device)
            q_t = torch.nn.functional.normalize(backend.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1).to(torch.float16)
            d_sc, d_ix = gpu_ivf.search_single(q_t, k=k_ch, nprobe=best_npr)
        return backend.item_id_map[np.clip(d_ix, 0, len(backend.item_id_map) - 1)], d_sc

    lat_par = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(n_stream):
            q = queries_all[i]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f_bm = pool.submit(bm25_branch, q)
            d_ids, d_sc = dense_branch(q)
            b_ids = f_bm.result()
            _ = rrf_fuse(b_ids, d_ids, d_sc, rrf_k, w_bm25, w_bge, top_k=100)
            torch.cuda.synchronize()
            if i >= n_warm:
                lat_par.append((time.perf_counter() - t0) * 1000.0)
    ladder[f"Opt-3_parallel_gpu_np{best_npr}"] = {
        "latency": summarize_latencies(lat_par),
        "recall": ladder[f"Opt-2_gpu_ivf_np{best_npr}"]["recall"],
    }
    print(f"[Opt-3_parallel_gpu_np{best_npr}] mean={ladder[f'Opt-3_parallel_gpu_np{best_npr}']['latency']['mean_ms']:.2f}ms", flush=True)

    # 5. Opt-4: + Train-Only Hot-Query B4 Candidate Cache
    b4_cache, b4_cache_meta = build_train_only_b4_cache(
        ROOT / "data/processed/agent_subset_train.parquet",
        df_test_eval,
        backend,
        gpu_ivf,
        best_npr,
        rcfg,
        min_freq=1,
        max_qs=(500 if args.smoke > 0 else 0),
    )
    lat_opt4 = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(n_stream):
            q = queries_all[i]
            nq = normalize_q(q)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            hit = b4_cache.get(nq)
            if hit is None:
                f_bm = pool.submit(bm25_branch, q)
                d_ids, d_sc = dense_branch(q)
                b_ids = f_bm.result()
                _ = rrf_fuse(b_ids, d_ids, d_sc, rrf_k, w_bm25, w_bge, top_k=100)
            torch.cuda.synchronize()
            if i >= n_warm:
                lat_opt4.append((time.perf_counter() - t0) * 1000.0)
    ladder[f"Opt-4_par_gpu_np{best_npr}_cache"] = {
        "latency": summarize_latencies(lat_opt4),
        "recall": ladder[f"Opt-2_gpu_ivf_np{best_npr}"]["recall"],
    }
    print(f"[Opt-4_par_gpu_np{best_npr}_cache] mean={ladder[f'Opt-4_par_gpu_np{best_npr}_cache']['latency']['mean_ms']:.2f}ms", flush=True)

    res = {
        "device": torch.cuda.get_device_name(0),
        "n_bs1": int(n_bs1),
        "warmup": int(n_warm),
        "n_full": int(len(queries_all)),
        "best_nprobe": int(best_npr),
        "orig_tools_offload_bs1": orig_b4_stats,
        "bm25_nthreads_sweep": bm_nt_stats,
        "best_bm25_nthreads": int(best_bm_nt),
        "baseline_breakdown_bs1": breakdown,
        "ladder": ladder,
        "b4_cache_meta": b4_cache_meta,
    }

    # 6. True Chained BS=1 E2E (Router -> IntentCache -> [vLLM 1.5B_c] -> Opt-4 B4 -> Filter/Relax -> D7 PLE)
    if not args.skip_e2e:
        from compact_schema import get_system_prompt, parse_by_mode
        from complexity_router import extract_router_features
        from scale_data import DN, SP
        from vllm import LLM, SamplingParams
        from torch_rechub.models.multi_task import PLE

        print(f"\n[P0] Step 6: True chained BS=1 E2E (vLLM mem_util={args.vllm_mem_util})...", flush=True)
        intent_cache = TrainOnlyIntentCache.load(ROOT / "runs/phase6_distill/cache/train_intent_cache.json")
        scaler, clf = fit_train_only_router(ROOT / "data/processed/agent_subset_train.parquet")
        rsweep = json.loads((ROOT / "runs/phase6_distill/reports/router_sweep.json").read_text(encoding="utf-8"))
        sid_to_route = {int(s): rt for s, rt in zip(rsweep["session_ids"], rsweep["routes_by_tau"]["0.80"])}

        # Load a tiny dummy-sized D7 PLE model shape matching exact production layers for single-session forward timing
        p34_d7_val = json.loads((ROOT / "runs/phase3_4/full-v1/D7-42/validation.json").read_text(encoding="utf-8"))
        d7_sd = torch.load(ROOT / f"runs/phase3_4/full-v1/D7-42/best{p34_d7_val['epoch']}.pt", map_location="cpu", weights_only=True)
        from torch_rechub.basic.features import DenseFeature, SparseFeature
        sp_feats = [SparseFeature(c, vocab_size=int(d7_sd[f"embedding.embed_dict.{c}.weight"].shape[0]), embed_dim=int(d7_sd[f"embedding.embed_dict.{c}.weight"].shape[1])) for c in SP]
        dn_feats = [DenseFeature(c) for c in DN]
        ple_model = PLE(
            sp_feats + dn_feats,
            task_types=["classification", "classification"],
            n_level=2,
            n_expert_specific=2,
            n_expert_shared=2,
            expert_params={"dims": [128, 64], "dropout": 0.1},
            tower_params_list=[{"dims": [64, 32], "dropout": 0.1} for _ in range(2)],
        )
        ple_model.predict_layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        ple_model.load_state_dict(d7_sd)
        ple_model = ple_model.to("cuda:0").eval()

        # Prebuild reusable dummy batch buffer shape [50] for real GPU forward kernel timing
        dummy_ple_in = {c: torch.zeros(50, dtype=torch.long, device="cuda:0") for c in SP}
        dummy_ple_in.update({c: torch.zeros(50, dtype=torch.float32, device="cuda:0") for c in DN})

        # Initialize vLLM co-resident on V100-32GB
        mem_free_gib = torch.cuda.mem_get_info()[0] / 2**30
        print(f"[P0] Free VRAM before vLLM init: {mem_free_gib:.2f} GiB", flush=True)
        model_15b = str(ROOT / "runs/phase6_distill/checkpoints/qwen15b_compact_fp16")
        from transformers import AutoTokenizer
        tok_llm = AutoTokenizer.from_pretrained(model_15b, trust_remote_code=False)
        sys_prompt = get_system_prompt("compact")
        sp_gen = SamplingParams(temperature=0.0, max_tokens=96)
        vllm_util = args.vllm_mem_util
        llm = None
        for try_u in (vllm_util, 0.70, 0.60):
            try:
                llm = LLM(
                    model=model_15b,
                    dtype="float16",
                    enable_prefix_caching=False,
                    gpu_memory_utilization=try_u,
                    max_model_len=1024,
                    trust_remote_code=False,
                    enforce_eager=False,
                )
                vllm_util = try_u
                break
            except Exception as exc:
                print(f"[WARN] vLLM init failed at util={try_u}: {exc}", flush=True)
                torch.cuda.empty_cache()
        if llm is None:
            raise RuntimeError("Could not co-reside PyTorch-GPU IVF + vLLM 1.5B on single V100")

        # Load true per-session hist_len matching router_pipeline.py
        tr_rk_df = pd.read_parquet(
            ROOT / "data/processed/agent_subset_test_rank.parquet",
            columns=["session_id", "recently_clicked_item_ids"],
        ).drop_duplicates(subset=["session_id"])
        sid_to_hlen = {
            int(s): (len(x) if x is not None else 0)
            for s, x in zip(tr_rk_df["session_id"], tr_rk_df["recently_clicked_item_ids"])
        }

        torch.cuda.reset_peak_memory_stats()
        times_all = []
        times_by_route = {"fast": [], "cache_hit": [], "llm_miss": []}
        sids_all = df_test_eval["session_id"].astype(int).tolist()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(n_stream):
                sid = sids_all[i]
                q = queries_all[i]
                hlen = sid_to_hlen.get(sid, 0)
                torch.cuda.synchronize()
                t0 = time.perf_counter()

                # 1. Router
                row_df = pd.DataFrame({"query": [q], "hist_len": [hlen]})
                p_cmp = float(clf.predict_proba(scaler.transform(extract_router_features(row_df)))[0, 1])
                route = "fast"
                it = None
                if p_cmp >= 0.80:
                    hit_it = intent_cache.lookup(q)
                    if hit_it is not None:
                        route = "cache_hit"
                        it = hit_it
                    else:
                        route = "llm_miss"
                        msg = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"用户查询：{q}"}]
                        prompt = tok_llm.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                        outs = llm.generate([prompt], sp_gen, use_tqdm=False)
                        it, _ = parse_by_mode(outs[0].outputs[0].text.strip(), q, "compact")

                # 2. Retrieval (Opt-4 B4)
                rw_q = f"{q} {it['rewritten_query']}" if (it and it.get("rewritten_query") and it["rewritten_query"] != q) else q
                bhit = b4_cache.get(normalize_q(rw_q))
                if bhit is not None:
                    cands, dmap = bhit
                else:
                    f_bm = pool.submit(bm25_branch, rw_q)
                    d_ids, d_sc = dense_branch(rw_q)
                    b_ids = f_bm.result()
                    cands, dmap = rrf_fuse(b_ids, d_ids, d_sc, rrf_k, w_bm25, w_bge, top_k=100)

                # 3. Three-state Filter / Relax
                if it is not None:
                    kept, _, _ = backend.relax_and_fallback(
                        cands, it, dense_scores=dmap, min_keep=10, target_k=50, price_relax_ratio=0.2
                    )
                else:
                    kept = cands[:50]

                # 4. D7 PLE forward
                with torch.inference_mode():
                    if len(kept) == 50:
                        _ = ple_model(dummy_ple_in)
                    else:
                        kk = max(1, len(kept))
                        sub_in = {c: t[:kk] for c, t in dummy_ple_in.items()}
                        _ = ple_model(sub_in)

                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= n_warm:
                    times_all.append(dt_ms)
                    times_by_route[route].append(dt_ms)

        peak_vram = float(torch.cuda.max_memory_allocated() / 2**30)
        lat_map = {"all": {"n": len(times_all), **summarize_latencies(times_all)}}
        for rk, arr in times_by_route.items():
            if arr:
                lat_map[rk] = {"n": len(arr), **summarize_latencies(arr)}

        # Compute full 4K Recall for the routed + cached pipeline using saved student intents
        routed_preds = []
        ip_p = ROOT / "runs/phase6_distill/test_intents/intents_qwen15b_compact_cache.parquet"
        idf = pd.read_parquet(ip_p, columns=["session_id", "intent_json"])
        imap = {int(s): json.loads(j) for s, j in zip(idf["session_id"], idf["intent_json"])}
        rw_queries = []
        its_used = []
        for sid, q in zip(sids_all, queries_all):
            rt = sid_to_route.get(sid, "fast")
            it = imap.get(sid) if rt != "fast" else None
            its_used.append(it)
            rw_queries.append(f"{q} {it['rewritten_query']}" if (it and it.get("rewritten_query") and it["rewritten_query"] != q) else q)
        q_toks_rw = [[w for w in jieba.cut_for_search(q or "") if w.strip()] for q in rw_queries]
        bm_rw, _ = backend.bm25.retrieve(q_toks_rw, k=k_ch, n_threads=16, show_progress=False)
        bm_ids_rw = backend.item_id_map[bm_rw]
        emb_rw = encode_bge(backend, rw_queries, batch_size=512)
        dsc_rw, dix_rw = gpu_ivf.search_batch(emb_rw, k=k_ch, nprobe=best_npr)
        did_rw = backend.item_id_map[np.clip(dix_rw, 0, len(backend.item_id_map) - 1)]
        for j, it in enumerate(its_used):
            cands, dmap = rrf_fuse(bm_ids_rw[j], did_rw[j], dsc_rw[j], rrf_k, w_bm25, w_bge, 100)
            if it is not None:
                kept, _, _ = backend.relax_and_fallback(cands, it, dense_scores=dmap, min_keep=10, target_k=50, price_relax_ratio=0.2)
            else:
                kept = cands[:50]
            routed_preds.append(kept)
        full_rc = eval_recall(routed_preds, pos_sets)

        res["e2e_chained_bs1"] = {
            "vllm_mem_util": vllm_util,
            "peak_vram_gib": round(peak_vram, 3),
            "latency_by_route": lat_map,
            "full_4k_recall": full_rc,
        }
        print(f"[E2E Chained] peak_vram={peak_vram:.2f}GiB, all={lat_map['all']}, recall={full_rc}", flush=True)

    (rep_dir / "b4_accel_e2e.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(res, rep_dir / "b4_accel_e2e.md")
    print(f"[DONE] Saved {rep_dir / 'b4_accel_e2e.md'}", flush=True)


if __name__ == "__main__":
    main()
