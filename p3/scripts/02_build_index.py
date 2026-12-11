#!/usr/bin/env python3
"""Phase 0 Index Builder: 6.63M bm25s inverted index + Dual-RTX5090 BGE-base-zh-v1.5 Faiss index."""
import argparse
import os
import time
from multiprocessing import Pool, get_context
from pathlib import Path

import bm25s
import faiss
import jieba
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from transformers import AutoModel, AutoTokenizer


STOP_PLACEHOLDERS = {"", "UNKNOWN", "无品牌", "None", "null"}


def build_doc_text(titles, brands, c1s, c2s, c3s):
    docs = []
    for t, b, c1, c2, c3 in zip(titles, brands, c1s, c2s, c3s):
        parts = [t or ""]
        for x in (b, c1, c2, c3):
            if x and x not in STOP_PLACEHOLDERS:
                parts.append(x)
        docs.append(" ".join(parts))
    return docs


def _jieba_chunk(texts):
    jieba.setLogLevel(60)
    return [[w for w in jieba.cut_for_search(t) if w.strip()] for t in texts]


def build_bm25s_index(docs, out_dir: Path, n_workers: int = 20):
    t0 = time.time()
    n = len(docs)
    chunk_size = max(1, (n + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [docs[i : i + chunk_size] for i in range(0, n, chunk_size)]
    print(f"[BM25] Tokenizing {n:,} docs with jieba ({n_workers} workers, {len(chunks)} chunks)...")
    tokenized = []
    with Pool(processes=n_workers) as pool:
        for idx, res in enumerate(pool.imap(_jieba_chunk, chunks), 1):
            tokenized.extend(res)
            if idx % 20 == 0 or idx == len(chunks):
                print(f"  tokenized {len(tokenized):,}/{n:,} ({time.time()-t0:.1f}s)")

    print("[BM25] Building bm25s index...")
    retriever = bm25s.BM25(method="lucene")
    retriever.index(tokenized, show_progress=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out_dir))
    print(f"[BM25] Saved bm25s index to {out_dir} in {time.time()-t0:.1f}s")


def _encode_worker(rank: int, world_size: int, model_name: str, docs_slice, out_part_path: str, batch_size: int, max_len: int):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    n = len(docs_slice)
    embs = np.empty((n, model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_texts = docs_slice[start:end]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device, non_blocking=True)
            out = model(**enc)
            # BGE uses CLS pooling + L2 normalize
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
            embs[start:end] = cls_emb.to(torch.float16).cpu().numpy()
            if (start // batch_size) % 200 == 0 or end == n:
                speed = end / max(time.time() - t0, 1e-6)
                print(f"  [GPU {rank}] encoded {end:,}/{n:,} ({speed:,.0f} docs/s, {time.time()-t0:.1f}s)", flush=True)

    np.save(out_part_path, embs)
    print(f"  [GPU {rank}] saved shard to {out_part_path}", flush=True)


def build_bge_faiss_index(docs, indices_dir: Path, cfg: dict):
    t0 = time.time()
    model_name = cfg["index"]["bge_model"]
    batch_size = int(cfg["index"]["bge_batch_size"])
    max_len = int(cfg["index"]["bge_max_length"])
    nlist = int(cfg["index"]["faiss_nlist"])
    nprobe = int(cfg["index"]["faiss_nprobe"])

    emb_path = indices_dir / "bge_base_fp16.npy"
    n = len(docs)

    if not emb_path.exists():
        n_gpus = torch.cuda.device_count()
        assert n_gpus >= 1, "No CUDA GPU available for BGE encoding!"
        print(f"[BGE] Encoding {n:,} items with {model_name} across {n_gpus} GPU(s) (bs={batch_size}, max_len={max_len})...")
        splits = np.array_split(np.arange(n), n_gpus)
        part_paths = [str(indices_dir / f"_bge_part_{r}.npy") for r in range(n_gpus)]

        ctx = get_context("spawn")
        procs = []
        for r in range(n_gpus):
            s_idx, e_idx = int(splits[r][0]), int(splits[r][-1]) + 1
            p = ctx.Process(
                target=_encode_worker,
                args=(r, n_gpus, model_name, docs[s_idx:e_idx], part_paths[r], batch_size, max_len),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"BGE encode worker exited with code {p.exitcode}")

        print("[BGE] Concatenating GPU shards into bge_base_fp16.npy...")
        parts = [np.load(pp) for pp in part_paths]
        full_embs = np.concatenate(parts, axis=0)
        np.save(emb_path, full_embs)
        for pp in part_paths:
            os.remove(pp)
        print(f"[BGE] Saved embeddings {full_embs.shape} ({full_embs.dtype}) in {time.time()-t0:.1f}s")
    else:
        print(f"[BGE] Reusing existing embeddings at {emb_path}")
        full_embs = np.load(emb_path, mmap_mode="r")

    t1 = time.time()
    dim = full_embs.shape[1]
    faiss.omp_set_num_threads(20)
    print(f"[Faiss] Training IndexIVFFlat(d={dim}, nlist={nlist}, IP) on 500k sampled vectors...")
    rng = np.random.default_rng(int(cfg["seed"]))
    sample_n = min(500_000, n)
    sample_idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    train_vecs = np.ascontiguousarray(full_embs[sample_idx], dtype=np.float32)

    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(train_vecs)
    del train_vecs

    print(f"[Faiss] Adding {n:,} vectors in chunks of 500,000...")
    chunk = 500_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        vecs = np.ascontiguousarray(full_embs[s:e], dtype=np.float32)
        index.add(vecs)
        print(f"  added {e:,}/{n:,} ({time.time()-t1:.1f}s)", flush=True)

    index.nprobe = nprobe
    faiss_path = indices_dir / f"faiss_bge_ivf{nlist}_flat.index"
    faiss.write_index(index, str(faiss_path))
    print(f"[Faiss] Saved {faiss_path} (ntotal={index.ntotal:,}, nprobe={nprobe}) in {time.time()-t1:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase0.yaml")
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-bge", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    indices_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[0/2] Loading items_enriched.parquet...")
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
    item_ids = tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    np.save(indices_dir / "item_id_map.npy", item_ids)
    docs = build_doc_text(
        tbl["item_title"].to_pylist(),
        tbl["brand_name"].to_pylist(),
        tbl["category_level1_name"].to_pylist(),
        tbl["category_level2_name"].to_pylist(),
        tbl["category_level3_name"].to_pylist(),
    )
    del tbl
    print(f"  Loaded {len(docs):,} items & saved item_id_map.npy ({time.time()-t0:.1f}s)")

    if not args.skip_bm25:
        build_bm25s_index(docs, indices_dir / "bm25s_items", n_workers=20)
    if not args.skip_bge:
        build_bge_faiss_index(docs, indices_dir, cfg)
    print(f"All index building finished in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
