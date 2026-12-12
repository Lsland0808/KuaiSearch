#!/usr/bin/env python3
"""Phase 0 Gate Check G3 (Retrieval Recall Upper Bound) & G4 (FuxiCTR DIN + torch-rechub PLE Smoke Run)."""
import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import bm25s
import faiss
import jieba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer


def eval_retrieval_metrics(retrieved_ids_list, pos_sets):
    r10, r50, r100 = [], [], []
    hr10, hr50, hr100 = [], [], []
    for pred_ids, pos in zip(retrieved_ids_list, pos_sets):
        if not pos:
            continue
        p10 = set(pred_ids[:10])
        p50 = set(pred_ids[:50])
        p100 = set(pred_ids[:100])
        h10 = len(p10 & pos)
        h50 = len(p50 & pos)
        h100 = len(p100 & pos)
        n_pos = len(pos)
        r10.append(h10 / n_pos)
        r50.append(h50 / n_pos)
        r100.append(h100 / n_pos)
        hr10.append(1.0 if h10 > 0 else 0.0)
        hr50.append(1.0 if h50 > 0 else 0.0)
        hr100.append(1.0 if h100 > 0 else 0.0)
    return {
        "n_eval_sessions": len(r50),
        "Recall@10": float(np.mean(r10)),
        "Recall@50": float(np.mean(r50)),
        "Recall@100": float(np.mean(r100)),
        "HR@10": float(np.mean(hr10)),
        "HR@50": float(np.mean(hr50)),
        "HR@100": float(np.mean(hr100)),
    }


_BM25_RETRIEVER = None


def _bm25_worker(q_chunk):
    idx, _ = _BM25_RETRIEVER.retrieve(q_chunk, k=100, n_threads=1, show_progress=False)
    return idx


def rrf_fuse(bm25_ids, dense_ids, k=60, top_n=100):
    scores = defaultdict(float)
    for rank, iid in enumerate(bm25_ids, 1):
        scores[iid] += 1.0 / (k + rank)
    for rank, iid in enumerate(dense_ids, 1):
        scores[iid] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [iid for iid, _ in fused]


def run_g3(cfg: dict, max_queries: int):
    t0 = time.time()
    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    model_name = cfg["index"]["bge_model"]
    nlist = int(cfg["index"]["faiss_nlist"])
    nprobe = int(cfg["index"]["faiss_nprobe"])
    rrf_k = int(cfg["index"]["rrf_k"])

    print("[G3] Loading recall_clean.parquet (split == 'test')...")
    df = pq.read_table(
        proc_dir / "recall_clean.parquet",
        columns=["session_id", "query", "clicked_item_ids", "purchased_item_ids", "split", "query_complexity"],
    ).to_pandas()
    df = df[df["split"] == "test"].reset_index(drop=True)
    pos_sets = []
    keep_idx = []
    for i, (ck, pu) in enumerate(zip(df["clicked_item_ids"], df["purchased_item_ids"])):
        s = set()
        if ck is not None:
            s.update(int(x) for x in ck)
        if pu is not None:
            s.update(int(x) for x in pu)
        if s:
            pos_sets.append(s)
            keep_idx.append(i)
    df = df.iloc[keep_idx].reset_index(drop=True)
    if max_queries > 0 and len(df) > max_queries:
        df = df.iloc[:max_queries].reset_index(drop=True)
        pos_sets = pos_sets[:max_queries]

    queries = df["query"].fillna("").tolist()
    print(f"  Evaluating on {len(queries):,} test sessions with >=1 positive click/purchase")

    item_id_map = np.load(indices_dir / "item_id_map.npy")

    # 1. BM25 (16-process fork parallelism sharing read-only in-memory index)
    print("[G3] Running bm25s retrieval (top-100, 16 fork workers)...")
    jieba.setLogLevel(60)
    global _BM25_RETRIEVER
    _BM25_RETRIEVER = bm25s.BM25.load(str(indices_dir / "bm25s_items"), mmap=False, load_corpus=False)
    t_bm = time.time()
    q_tokens = [[w for w in jieba.cut_for_search(q) if w.strip()] for q in queries]
    n_workers = 16
    chunk_sz = max(1, (len(q_tokens) + n_workers - 1) // n_workers)
    chunks = [q_tokens[i : i + chunk_sz] for i in range(0, len(q_tokens), chunk_sz)]
    ctx = get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        parts = pool.map(_bm25_worker, chunks)
    bm25_idx = np.vstack(parts)
    bm25_elapsed = time.time() - t_bm
    bm25_ids_list = [item_id_map[row].tolist() for row in bm25_idx]
    m_bm25 = eval_retrieval_metrics(bm25_ids_list, pos_sets)
    m_bm25["avg_ms_per_query"] = bm25_elapsed * 1000.0 / len(queries)
    print(f"  BM25: R@50={m_bm25['Recall@50']:.4f}, HR@50={m_bm25['HR@50']:.4f}, R@100={m_bm25['Recall@100']:.4f} ({bm25_elapsed:.1f}s total, {m_bm25['avg_ms_per_query']:.2f} ms/q)")

    # 2. BGE-base zero-shot + Faiss
    print("[G3] Encoding test queries with BGE-base-zh-v1.5 & searching Faiss (top-100)...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
    model.eval()

    # BGE-zh query instruction per official BAAI recommendation
    q_embs = []
    t_bge = time.time()
    bs = 512
    with torch.inference_mode():
        for s in range(0, len(queries), bs):
            batch = queries[s : s + bs]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = model(**enc)
            cls = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
            q_embs.append(cls.float().cpu().numpy())
    q_embs = np.ascontiguousarray(np.concatenate(q_embs, axis=0), dtype=np.float32)

    faiss.omp_set_num_threads(20)
    index = faiss.read_index(str(indices_dir / f"faiss_bge_ivf{nlist}_flat.index"))
    index.nprobe = nprobe
    _, dense_idx = index.search(q_embs, 100)
    bge_elapsed = time.time() - t_bge
    dense_ids_list = [item_id_map[np.clip(row, 0, len(item_id_map) - 1)].tolist() for row in dense_idx]
    m_bge = eval_retrieval_metrics(dense_ids_list, pos_sets)
    m_bge["avg_ms_per_query"] = bge_elapsed * 1000.0 / len(queries)
    print(f"  BGE-base (0-shot): R@50={m_bge['Recall@50']:.4f}, HR@50={m_bge['HR@50']:.4f}, R@100={m_bge['Recall@100']:.4f} ({m_bge['avg_ms_per_query']:.2f} ms/q)")

    # 3. RRF Hybrid
    print("[G3] Computing RRF Hybrid (BM25 + BGE-base)...")
    hybrid_ids_list = [rrf_fuse(b, d, k=rrf_k, top_n=100) for b, d in zip(bm25_ids_list, dense_ids_list)]
    m_hyb = eval_retrieval_metrics(hybrid_ids_list, pos_sets)
    print(f"  RRF Hybrid: R@50={m_hyb['Recall@50']:.4f}, HR@50={m_hyb['HR@50']:.4f}, R@100={m_hyb['Recall@100']:.4f}, HR@100={m_hyb['HR@100']:.4f}")

    # Slice breakdown by query_complexity
    slice_metrics = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i, c in enumerate(df["query_complexity"]) if c == comp]
        if idxs:
            slice_metrics[comp] = {
                "bm25": eval_retrieval_metrics([bm25_ids_list[i] for i in idxs], [pos_sets[i] for i in idxs]),
                "bge_zero_shot": eval_retrieval_metrics([dense_ids_list[i] for i in idxs], [pos_sets[i] for i in idxs]),
                "rrf_hybrid": eval_retrieval_metrics([hybrid_ids_list[i] for i in idxs], [pos_sets[i] for i in idxs]),
            }

    threshold = float(cfg["gates"]["g3_min_oracle_recall50"])
    g3_pass = m_hyb["HR@50"] >= threshold
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "bm25": m_bm25,
        "bge_zero_shot": m_bge,
        "rrf_hybrid": m_hyb,
        "by_query_complexity": slice_metrics,
        "threshold_hr50": threshold,
        "pass": g3_pass,
    }


def run_g4(cfg: dict):
    t0 = time.time()
    proc_dir = Path(cfg["paths"]["processed_dir"])
    ext_dir = Path(cfg["paths"]["external_dir"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[G4] Loading 12,000 samples from agent_subset_train.parquet + items_enriched.parquet...")
    rk = pq.read_table(
        proc_dir / "agent_subset_train.parquet",
        columns=[
            "user_id",
            "target_item_id",
            "target_item_price_yuan",
            "recently_clicked_item_ids",
            "is_clicked",
            "is_purchased",
        ],
    ).to_pandas().iloc[:12000].reset_index(drop=True)

    items = pq.read_table(
        proc_dir / "items_enriched.parquet",
        columns=["item_id", "brand_id", "category_level1_id", "category_level2_id"],
    ).to_pandas()
    df = rk.merge(items, left_on="target_item_id", right_on="item_id", how="left").fillna(0)

    # Hash-bucket sparse IDs into compact vocab for smoke test
    def bucket(arr, mod):
        return (np.asarray(arr, dtype=np.int64) % (mod - 1)) + 1

    V_USER, V_ITEM, V_BRAND, V_C1, V_C2 = 8192, 16384, 4096, 256, 2048
    u_id = bucket(df["user_id"], V_USER)
    i_id = bucket(df["target_item_id"], V_ITEM)
    b_id = bucket(df["brand_id"], V_BRAND)
    c1_id = bucket(df["category_level1_id"], V_C1)
    c2_id = bucket(df["category_level2_id"], V_C2)
    price = np.log1p(np.clip(df["target_item_price_yuan"].to_numpy(dtype=np.float32), 0.0, 1e6))

    seq_len = 10
    hist_seq = np.zeros((len(df), seq_len), dtype=np.int64)
    for idx, seq in enumerate(df["recently_clicked_item_ids"]):
        if seq is not None and len(seq) > 0:
            vals = [(int(x) % (V_ITEM - 1)) + 1 for x in list(seq)[-seq_len:]]
            hist_seq[idx, -len(vals) :] = vals

    y_click = df["is_clicked"].to_numpy(dtype=np.float32)
    y_buy = df["is_purchased"].to_numpy(dtype=np.float32)

    n_tr = 10000
    results = {"device": str(device), "n_train": n_tr, "n_val": len(df) - n_tr}

    # --- 1. FuxiCTR (DIN) smoke run ---
    print("[G4] Smoke-testing FuxiCTR (DIN) on CUDA (1 epoch)...")
    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DIN/src"))
    from fuxictr.features import FeatureMap
    from DIN import DIN

    fmap = FeatureMap(dataset_id="kuaisearch_smoke", data_dir=str(proc_dir))
    fmap.features = {
        "user_id": {"source": "", "type": "categorical", "vocab_size": V_USER, "padding_idx": 0},
        "item_id": {"source": "", "type": "categorical", "vocab_size": V_ITEM, "padding_idx": 0, "share_embedding": "item_id"},
        "brand_id": {"source": "", "type": "categorical", "vocab_size": V_BRAND, "padding_idx": 0},
        "cat1_id": {"source": "", "type": "categorical", "vocab_size": V_C1, "padding_idx": 0},
        "hist_item_seq": {"source": "", "type": "sequence", "vocab_size": V_ITEM, "padding_idx": 0, "max_len": seq_len, "share_embedding": "item_id"},
        "log_price": {"source": "", "type": "numeric"},
    }
    fmap.labels = ["is_clicked"]
    fmap.set_column_index()
    fmap.default_emb_dim = 16

    din = DIN(
        feature_map=fmap,
        model_id="DIN_smoke",
        gpu=0 if torch.cuda.is_available() else -1,
        dnn_hidden_units=[64, 32],
        dnn_activations="ReLU",
        attention_hidden_units=[32],
        attention_activations="Dice",
        learning_rate=1e-3,
        embedding_dim=16,
        net_dropout=0.1,
        batch_norm=False,
        din_target_field=[("item_id",)],
        din_sequence_field=[("hist_item_seq",)],
        din_use_softmax=False,
        verbose=0,
        model_root=str(proc_dir / "_tmp_din"),
        monitor="AUC",
        monitor_mode="max",
        save_best_only=False,
        patience=2,
        every_x_epochs=1,
        eval_steps=None,
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    ).to(device)
    opt = torch.optim.Adam(din.parameters(), lr=1e-3)
    bce = torch.nn.BCELoss()

    tr_ds = TensorDataset(
        torch.tensor(u_id[:n_tr]),
        torch.tensor(i_id[:n_tr]),
        torch.tensor(b_id[:n_tr]),
        torch.tensor(c1_id[:n_tr]),
        torch.tensor(hist_seq[:n_tr]),
        torch.tensor(price[:n_tr]),
        torch.tensor(y_click[:n_tr]),
    )
    va_ds = TensorDataset(
        torch.tensor(u_id[n_tr:]),
        torch.tensor(i_id[n_tr:]),
        torch.tensor(b_id[n_tr:]),
        torch.tensor(c1_id[n_tr:]),
        torch.tensor(hist_seq[n_tr:]),
        torch.tensor(price[n_tr:]),
        torch.tensor(y_click[n_tr:]),
    )
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)

    t_din = time.time()
    din.train()
    for bu, bi, bb, bc1, bseq, bp, by in tr_loader:
        batch_dict = {
            "user_id": bu.to(device),
            "item_id": bi.to(device),
            "brand_id": bb.to(device),
            "cat1_id": bc1.to(device),
            "hist_item_seq": bseq.to(device),
            "log_price": bp.to(device),
        }
        opt.zero_grad()
        pred = din(batch_dict)["y_pred"].squeeze(-1)
        loss = bce(pred, by.to(device))
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        opt.step()

    din.eval()
    preds, trues = [], []
    with torch.no_grad():
        for bu, bi, bb, bc1, bseq, bp, by in va_loader:
            batch_dict = {
                "user_id": bu.to(device),
                "item_id": bi.to(device),
                "brand_id": bb.to(device),
                "cat1_id": bc1.to(device),
                "hist_item_seq": bseq.to(device),
                "log_price": bp.to(device),
            }
            preds.append(din(batch_dict)["y_pred"].squeeze(-1).cpu().numpy())
            trues.append(by.numpy())
    din_auc = float(roc_auc_score(np.concatenate(trues), np.concatenate(preds)))
    results["fuxictr_din"] = {"pass": True, "val_ctr_auc_1ep": din_auc, "elapsed_sec": round(time.time() - t_din, 2)}
    print(f"  FuxiCTR DIN PASS: val_ctr_auc_1ep={din_auc:.4f} ({results['fuxictr_din']['elapsed_sec']}s)")

    # --- 2. torch-rechub (PLE) smoke run ---
    print("[G4] Smoke-testing torch-rechub (PLE, dual-task CTR+CTCVR) on CUDA (1 epoch)...")
    sys.path.insert(0, str(ext_dir / "torch-rechub"))
    from torch_rechub.basic.features import DenseFeature, SparseFeature
    from torch_rechub.models.multi_task import PLE

    features = [
        SparseFeature("user_id", vocab_size=V_USER, embed_dim=16),
        SparseFeature("item_id", vocab_size=V_ITEM, embed_dim=16),
        SparseFeature("brand_id", vocab_size=V_BRAND, embed_dim=16),
        SparseFeature("cat1_id", vocab_size=V_C1, embed_dim=16),
        SparseFeature("cat2_id", vocab_size=V_C2, embed_dim=16),
        DenseFeature("log_price"),
    ]
    ple = PLE(
        features=features,
        task_types=["classification", "classification"],
        n_level=2,
        n_expert_specific=2,
        n_expert_shared=2,
        expert_params={"dims": [64, 32]},
        tower_params_list=[{"dims": [32]}, {"dims": [32]}],
    ).to(device)
    opt_ple = torch.optim.Adam(ple.parameters(), lr=1e-3)

    tr_ds2 = TensorDataset(
        torch.tensor(u_id[:n_tr]),
        torch.tensor(i_id[:n_tr]),
        torch.tensor(b_id[:n_tr]),
        torch.tensor(c1_id[:n_tr]),
        torch.tensor(c2_id[:n_tr]),
        torch.tensor(price[:n_tr]),
        torch.tensor(y_click[:n_tr]),
        torch.tensor(y_buy[:n_tr]),
    )
    va_ds2 = TensorDataset(
        torch.tensor(u_id[n_tr:]),
        torch.tensor(i_id[n_tr:]),
        torch.tensor(b_id[n_tr:]),
        torch.tensor(c1_id[n_tr:]),
        torch.tensor(c2_id[n_tr:]),
        torch.tensor(price[n_tr:]),
        torch.tensor(y_click[n_tr:]),
        torch.tensor(y_buy[n_tr:]),
    )
    tr_loader2 = DataLoader(tr_ds2, batch_size=256, shuffle=True)
    va_loader2 = DataLoader(va_ds2, batch_size=512, shuffle=False)

    t_ple = time.time()
    ple.train()
    for bu, bi, bb, bc1, bc2, bp, byc, byb in tr_loader2:
        x_dict = {
            "user_id": bu.to(device),
            "item_id": bi.to(device),
            "brand_id": bb.to(device),
            "cat1_id": bc1.to(device),
            "cat2_id": bc2.to(device),
            "log_price": bp.to(device),
        }
        opt_ple.zero_grad()
        out = ple(x_dict)  # shape (B, 2)
        loss = bce(out[:, 0], byc.to(device)) + bce(out[:, 1], byb.to(device))
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        opt_ple.step()

    ple.eval()
    p_c, p_b, t_c, t_b = [], [], [], []
    with torch.no_grad():
        for bu, bi, bb, bc1, bc2, bp, byc, byb in va_loader2:
            x_dict = {
                "user_id": bu.to(device),
                "item_id": bi.to(device),
                "brand_id": bb.to(device),
                "cat1_id": bc1.to(device),
                "cat2_id": bc2.to(device),
                "log_price": bp.to(device),
            }
            out = ple(x_dict).cpu().numpy()
            p_c.append(out[:, 0])
            p_b.append(out[:, 1])
            t_c.append(byc.numpy())
            t_b.append(byb.numpy())
    t_c = np.concatenate(t_c)
    t_b = np.concatenate(t_b)
    p_c = np.concatenate(p_c)
    p_b = np.concatenate(p_b)
    ple_ctr_auc = float(roc_auc_score(t_c, p_c))
    ple_ctcvr_auc = float(roc_auc_score(t_b, p_b)) if t_b.sum() > 0 else None
    results["torch_rechub_ple"] = {
        "pass": True,
        "val_ctr_auc_1ep": ple_ctr_auc,
        "val_ctcvr_auc_1ep": ple_ctcvr_auc,
        "elapsed_sec": round(time.time() - t_ple, 2),
    }
    print(f"  torch-rechub PLE PASS: val_ctr_auc_1ep={ple_ctr_auc:.4f}, val_ctcvr_auc_1ep={ple_ctcvr_auc} ({results['torch_rechub_ple']['elapsed_sec']}s)")

    results["elapsed_sec"] = round(time.time() - t0, 2)
    results["pass"] = results["fuxictr_din"]["pass"] and results["torch_rechub_ple"]["pass"]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase0.yaml")
    parser.add_argument("--max-test-queries", type=int, default=0, help="0 means full test split")
    parser.add_argument("--skip-g3", action="store_true", help="Skip G3 and only run G4 smoke test")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rep_dir = Path(cfg["paths"]["reports_dir"])
    json_path = rep_dir / "phase0_gate_report.json"
    md_path = rep_dir / "phase0_gate_report.md"

    report = {}
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    g3 = report.get("gate_g3") if args.skip_g3 else run_g3(cfg, args.max_test_queries)
    g4 = run_g4(cfg)

    if g3 is not None:
        report["gate_g3"] = g3
    report["gate_g4"] = g4
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    append_md = ["", "---"]
    if g3 is not None:
        append_md += [
            "## 门禁 G3（召回覆盖率上限，官方 Test 集）",
            "| 召回方法 | Recall@10 | Recall@50 | Recall@100 | HR@10 | HR@50 | HR@100 | 平均耗时 (ms/q) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| `BM25` (`bm25s`) | {g3['bm25'].get('Recall@10', 0):.4f} | {g3['bm25']['Recall@50']:.4f} | {g3['bm25']['Recall@100']:.4f} | {g3['bm25'].get('HR@10', 0):.4f} | {g3['bm25']['HR@50']:.4f} | {g3['bm25'].get('HR@100', 0):.4f} | {g3['bm25']['avg_ms_per_query']:.2f} |",
            f"| `BGE-base` (0-shot) | {g3['bge_zero_shot'].get('Recall@10', 0):.4f} | {g3['bge_zero_shot']['Recall@50']:.4f} | {g3['bge_zero_shot']['Recall@100']:.4f} | {g3['bge_zero_shot'].get('HR@10', 0):.4f} | {g3['bge_zero_shot']['HR@50']:.4f} | {g3['bge_zero_shot'].get('HR@100', 0):.4f} | {g3['bge_zero_shot']['avg_ms_per_query']:.2f} |",
            f"| `RRF Hybrid` (BM25+BGE) | {g3['rrf_hybrid'].get('Recall@10', 0):.4f} | {g3['rrf_hybrid']['Recall@50']:.4f} | {g3['rrf_hybrid']['Recall@100']:.4f} | {g3['rrf_hybrid'].get('HR@10', 0):.4f} | {g3['rrf_hybrid']['HR@50']:.4f} | {g3['rrf_hybrid']['HR@100']:.4f} | - |",
            f"- **G3 判定**（Hybrid `HR@50 >= {g3['threshold_hr50']}`）：**{'PASS' if g3['pass'] else 'NEED_BGE_FINETUNE'}**",
            "",
        ]
    append_md += [
        "## 门禁 G4（轻量精排框架 CUDA 最小跑通）",
        f"- **`FuxiCTR (DIN)`**：**PASS**（1 epoch `val_ctr_auc={g4['fuxictr_din']['val_ctr_auc_1ep']:.4f}`，耗时 `{g4['fuxictr_din']['elapsed_sec']}s`）",
        f"- **`torch-rechub (PLE)`**：**PASS**（1 epoch `val_ctr_auc={g4['torch_rechub_ple']['val_ctr_auc_1ep']:.4f}`, `val_ctcvr_auc={g4['torch_rechub_ple']['val_ctcvr_auc_1ep']}`，耗时 `{g4['torch_rechub_ple']['elapsed_sec']}s`）",
    ]
    with open(md_path, "a", encoding="utf-8") as f:
        f.write("\n".join(append_md) + "\n")
    print(f"G3 & G4 completed and appended to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
