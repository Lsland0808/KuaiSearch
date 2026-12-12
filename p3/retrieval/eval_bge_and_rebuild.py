#!/usr/bin/env python3
"""Phase 1 Step 2b (B2): Re-encode 6.63M items with fine-tuned BGE on visible CUDA devices, rebuild Faiss, and evaluate."""
import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

from eval_bm25 import eval_metrics, load_test_sessions


STOP_PLACEHOLDERS = {"", "UNKNOWN", "无品牌", "None", "null"}


def build_doc_texts(proc_dir: Path):
    tbl = pq.read_table(
        proc_dir / "items_enriched.parquet",
        columns=[
            "item_id",
            "item_title",
            "brand_name",
            "category_level1_name",
            "category_level2_name",
            "category_level3_name",
        ],
    )
    docs = []
    for t, b, c1, c2, c3 in zip(
        tbl["item_title"].to_pylist(),
        tbl["brand_name"].to_pylist(),
        tbl["category_level1_name"].to_pylist(),
        tbl["category_level2_name"].to_pylist(),
        tbl["category_level3_name"].to_pylist(),
    ):
        parts = [t or ""]
        for x in (b, c1, c2, c3):
            if x and x not in STOP_PLACEHOLDERS:
                parts.append(x)
        docs.append(" ".join(parts))
    return docs


def _encode_worker(rank: int, model_path: str, docs_slice, out_part_path: str, batch_size: int, max_len: int):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()

    n = len(docs_slice)
    embs = np.empty((n, model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            enc = tokenizer(
                docs_slice[start:end],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device, non_blocking=True)
            out = model(**enc)
            cls = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
            embs[start:end] = cls.to(torch.float16).cpu().numpy()
            if (start // batch_size) % 200 == 0 or end == n:
                spd = end / max(time.time() - t0, 1e-6)
                print(f"  [GPU {rank}] encoded {end:,}/{n:,} ({spd:,.0f} docs/s, {time.time()-t0:.1f}s)", flush=True)
    np.save(out_part_path, embs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    bcfg = cfg["bge_ft"]
    model_path = bcfg["output_dir"]
    bs = int(bcfg["encode_batch_size"])
    max_len = int(bcfg["max_doc_len"])
    nlist = int(bcfg["faiss_nlist"])
    nprobe = int(bcfg["faiss_nprobe"])

    emb_path = indices_dir / "bge_ft_fp16.npy"
    faiss_path = indices_dir / f"faiss_bge_ft_ivf{nlist}_flat.index"

    if not emb_path.exists():
        print("[B2 Index] Loading 6.63M docs & encoding on visible CUDA devices...")
        docs = build_doc_texts(proc_dir)
        n = len(docs)
        n_gpus = torch.cuda.device_count()
        splits = np.array_split(np.arange(n), n_gpus)
        part_paths = [str(indices_dir / f"_bge_ft_part_{r}.npy") for r in range(n_gpus)]
        ctx = get_context("spawn")
        procs = []
        for r in range(n_gpus):
            s_i, e_i = int(splits[r][0]), int(splits[r][-1]) + 1
            p = ctx.Process(target=_encode_worker, args=(r, model_path, docs[s_i:e_i], part_paths[r], bs, max_len))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Encode worker failed with exitcode {p.exitcode}")
        full_embs = np.concatenate([np.load(pp) for pp in part_paths], axis=0)
        np.save(emb_path, full_embs)
        for pp in part_paths:
            os.remove(pp)
        print(f"[B2 Index] Saved {emb_path} {full_embs.shape} in {time.time()-t0:.1f}s")
    else:
        full_embs = np.load(emb_path, mmap_mode="r")

    if not faiss_path.exists():
        t1 = time.time()
        n, dim = full_embs.shape
        faiss.omp_set_num_threads(20)
        rng = np.random.default_rng(int(cfg["seed"]))
        sample_idx = np.sort(rng.choice(n, size=min(500_000, n), replace=False))
        train_vecs = np.ascontiguousarray(full_embs[sample_idx], dtype=np.float32)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(train_vecs)
        del train_vecs
        for s in range(0, n, 500_000):
            e = min(s + 500_000, n)
            index.add(np.ascontiguousarray(full_embs[s:e], dtype=np.float32))
        index.nprobe = nprobe
        faiss.write_index(index, str(faiss_path))
        print(f"[B2 Index] Built & saved {faiss_path} in {time.time()-t1:.1f}s")
    else:
        faiss.omp_set_num_threads(20)
        index = faiss.read_index(str(faiss_path))
        index.nprobe = nprobe

    # Evaluate on full test & 4K Agent subset
    print("[B2 Eval] Evaluating fine-tuned BGE on official test set...")
    df, pos_sets, is_sub = load_test_sessions(proc_dir)
    queries = df["query"].fillna("").tolist()
    item_id_map = np.load(indices_dir / "item_id_map.npy")

    device = "cuda:0"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()
    t_q = time.time()
    q_embs = []
    with torch.inference_mode():
        for s in range(0, len(queries), 512):
            enc = tokenizer(queries[s : s + 512], padding=True, truncation=True, max_length=32, return_tensors="pt").to(device)
            cls = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_embs.append(cls.float().cpu().numpy())
    q_embs = np.ascontiguousarray(np.concatenate(q_embs, axis=0), dtype=np.float32)
    dense_scores, dense_idx = index.search(q_embs, 100)
    q_elapsed = time.time() - t_q

    pred_ids_mat = item_id_map[np.clip(dense_idx, 0, len(item_id_map) - 1)].astype(np.int64)
    np.save(indices_dir / "cache_bge_ft_test_top100.npy", pred_ids_mat)
    np.save(indices_dir / "cache_bge_ft_test_scores.npy", dense_scores.astype(np.float32))
    pred_list = pred_ids_mat.tolist()

    full_m = eval_metrics(pred_list, pos_sets)
    full_m["avg_ms_per_query"] = q_elapsed * 1000.0 / len(queries)
    sub_idx = np.where(is_sub)[0].tolist()
    sub_m = eval_metrics([pred_list[i] for i in sub_idx], [pos_sets[i] for i in sub_idx])

    slices = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i, c in enumerate(df["query_complexity"]) if c == comp]
        slices[comp] = eval_metrics([pred_list[i] for i in idxs], [pos_sets[i] for i in idxs])

    out = {
        "method": "B2_BGE_base_finetuned",
        "elapsed_sec": round(time.time() - t0, 2),
        "full_test": full_m,
        "agent_subset_test": sub_m,
        "by_query_complexity": slices,
    }
    out_path = rep_dir / "b2_bge_ft.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[B2 Eval] Done -> Full R@50={full_m['Recall@50']:.4f}, HR@50={full_m['HR@50']:.4f}, R@10={full_m['Recall@10']:.4f} ({full_m['avg_ms_per_query']:.2f} ms/q)")


if __name__ == "__main__":
    main()
