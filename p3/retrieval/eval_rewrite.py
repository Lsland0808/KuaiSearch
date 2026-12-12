#!/usr/bin/env python3
"""Phase 1 Step 5 (B5): Single-turn LLM Query Rewrite (Rec-R1 prompt paradigm) + Same B4 Hybrid Retrieval on 4K Agent Subset."""
import argparse
import json
import time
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
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from eval_bm25 import eval_metrics, load_test_sessions
from eval_hybrid import apply_price_rule_filter, rrf_fuse


SYSTEM_PROMPT = (
    "你是电商搜索查询改写专家。请将用户的中文购物查询改写为更精准、利于商品标题匹配的检索词。"
    "要求：1) 保留核心品类、品牌、人群、属性与价格/预算意图；2) 补充常见商品同义词或规范类目词；"
    "3) 严禁编造用户未提及的品牌或属性；4) 只输出一行精简的改写后检索词（不超过25个字），不要任何解释。"
)


def _rewrite_worker(rank: int, model_path: str, queries_slice, batch_size: int, max_new_tokens: int, out_json: str):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()

    rewritten, in_toks, out_toks = [], [], []
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(queries_slice), batch_size):
            batch_q = queries_slice[s : s + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"原始查询：{q}"},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in batch_q
            ]
            enc = tokenizer(prompts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            prompt_len = enc.input_ids.shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = gen[:, prompt_len:]
            texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for orig, rw, inp_mask, out_ids in zip(batch_q, texts, enc.attention_mask, new_tokens):
                clean = rw.strip().splitlines()[0].strip() if rw.strip() else orig
                rewritten.append(clean if clean else orig)
                in_toks.append(int(inp_mask.sum().item()))
                out_toks.append(int((out_ids != tokenizer.pad_token_id).sum().item()))
            if (s // batch_size) % 10 == 0 or s + batch_size >= len(queries_slice):
                print(f"  [B5 GPU {rank}] rewrote {min(s+batch_size, len(queries_slice))}/{len(queries_slice)} ({time.time()-t0:.1f}s)", flush=True)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"rewritten": rewritten, "in_tokens": in_toks, "out_tokens": out_toks, "elapsed": time.time() - t0}, f, ensure_ascii=False)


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
    rcfg = cfg["rewrite_b5"]

    df_full, pos_sets_full, is_sub = load_test_sessions(proc_dir)
    sub_idx = np.where(is_sub)[0].tolist()
    df = df_full.iloc[sub_idx].reset_index(drop=True)
    pos_sets = [pos_sets_full[i] for i in sub_idx]
    orig_queries = df["query"].fillna("").tolist()

    rw_cache_path = proc_dir / "b5_rewritten_queries_4k.parquet"
    if rw_cache_path.exists():
        print(f"[B5 Rewrite] Reusing cached rewritten queries at {rw_cache_path}")
        rw_df = pd.read_parquet(rw_cache_path)
        rewritten = rw_df["rewritten_query"].tolist()
        avg_in_tok = float(rw_df["in_tokens"].mean())
        avg_out_tok = float(rw_df["out_tokens"].mean())
        llm_elapsed = float(rw_df["llm_elapsed_total"].iloc[0])
    else:
        n_gpus = torch.cuda.device_count()
        print(f"[B5 Rewrite] Rewriting {len(orig_queries):,} queries with {rcfg['llm_model']} across {n_gpus} GPU(s)...")
        splits = np.array_split(np.arange(len(orig_queries)), n_gpus)
        part_jsons = [str(proc_dir / f"_b5_rw_part_{r}.json") for r in range(n_gpus)]
        ctx = get_context("spawn")
        procs = []
        t_llm = time.time()
        for r in range(n_gpus):
            s_i, e_i = int(splits[r][0]), int(splits[r][-1]) + 1
            p = ctx.Process(
                target=_rewrite_worker,
                args=(r, rcfg["llm_model"], orig_queries[s_i:e_i], int(rcfg["batch_size"]), int(rcfg["max_new_tokens"]), part_jsons[r]),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Rewrite worker failed with exitcode {p.exitcode}")
        llm_elapsed = time.time() - t_llm
        rewritten, in_toks, out_toks = [], [], []
        for pj in part_jsons:
            with open(pj, "r", encoding="utf-8") as f:
                d = json.load(f)
            rewritten.extend(d["rewritten"])
            in_toks.extend(d["in_tokens"])
            out_toks.extend(d["out_tokens"])
            Path(pj).unlink(missing_ok=True)
        avg_in_tok = float(np.mean(in_toks))
        avg_out_tok = float(np.mean(out_toks))
        pd.DataFrame({
            "user_id": df["user_id"],
            "session_id": df["session_id"],
            "orig_query": orig_queries,
            "rewritten_query": rewritten,
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "llm_elapsed_total": llm_elapsed,
        }).to_parquet(rw_cache_path, index=False)

    # Combine original + rewritten query into same B4 Hybrid Retrieval (fair comparison: same BM25 + BGE-ft index, K=50)
    combined_queries = [f"{o} {r}" if r != o else o for o, r in zip(orig_queries, rewritten)]
    item_id_map = np.load(indices_dir / "item_id_map.npy")

    print("[B5 Retrieve] Running BM25 on rewritten queries...")
    jieba.setLogLevel(60)
    retriever = bm25s.BM25.load(str(indices_dir / "bm25s_items"), mmap=False, load_corpus=False)
    try:
        retriever.activate_numba_scorer()
    except Exception:
        pass
    t_ret = time.time()
    q_tokens = [[w for w in jieba.cut_for_search(q) if w.strip()] for q in combined_queries]
    bm25_idx, _ = retriever.retrieve(q_tokens, k=100, n_threads=16, show_progress=True)
    bm25_ids = item_id_map[bm25_idx].astype(np.int64)

    print("[B5 Retrieve] Running BGE-ft Faiss on rewritten queries...")
    device = "cuda:0"
    bge_path = cfg["bge_ft"]["output_dir"]
    bge_tok = AutoTokenizer.from_pretrained(bge_path)
    bge_mod = AutoModel.from_pretrained(bge_path, torch_dtype=torch.float16).to(device)
    bge_mod.eval()
    q_embs = []
    with torch.inference_mode():
        for s in range(0, len(combined_queries), 512):
            enc = bge_tok(combined_queries[s : s + 512], padding=True, truncation=True, max_length=48, return_tensors="pt").to(device)
            cls = torch.nn.functional.normalize(bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
            q_embs.append(cls.float().cpu().numpy())
    q_embs = np.ascontiguousarray(np.concatenate(q_embs, axis=0), dtype=np.float32)

    faiss.omp_set_num_threads(20)
    nlist = int(cfg["bge_ft"]["faiss_nlist"])
    index = faiss.read_index(str(indices_dir / f"faiss_bge_ft_ivf{nlist}_flat.index"))
    index.nprobe = int(cfg["bge_ft"]["faiss_nprobe"])
    _, dense_idx = index.search(q_embs, 100)
    dense_ids = item_id_map[np.clip(dense_idx, 0, len(item_id_map) - 1)].astype(np.int64)
    ret_elapsed = time.time() - t_ret

    itbl = pq.read_table(proc_dir / "items_enriched.parquet", columns=["item_id", "price_median_yuan"])
    ids_arr = itbl["item_id"].to_numpy(zero_copy_only=False)
    pr_arr = itbl["price_median_yuan"].to_numpy(zero_copy_only=False)
    valid = ~np.isnan(pr_arr)
    price_map = dict(zip(ids_arr[valid].tolist(), pr_arr[valid].tolist()))

    rrf_k = int(cfg["hybrid"]["rrf_k"])
    w_bm25 = float(cfg["hybrid"]["w_bm25"])
    w_bge = float(cfg["hybrid"]["w_bge"])
    fused = [
        apply_price_rule_filter(rrf_fuse(b, d, k=rrf_k, w_bm25=w_bm25, w_bge=w_bge, top_n=100), oq, price_map, min_keep=50)
        for b, d, oq in zip(bm25_ids, dense_ids, orig_queries)
    ]

    sub_m = eval_metrics(fused, pos_sets)
    sub_m["avg_llm_ms_per_query"] = llm_elapsed * 1000.0 / len(orig_queries)
    sub_m["avg_ret_ms_per_query"] = ret_elapsed * 1000.0 / len(orig_queries)
    sub_m["avg_in_tokens"] = avg_in_tok
    sub_m["avg_out_tokens"] = avg_out_tok

    slices = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i, c in enumerate(df["query_complexity"]) if c == comp]
        if idxs:
            slices[comp] = eval_metrics([fused[i] for i in idxs], [pos_sets[i] for i in idxs])

    out = {
        "method": "B5_SingleTurn_LLM_Rewrite_Hybrid",
        "llm_model": rcfg["llm_model"],
        "elapsed_sec": round(time.time() - t0, 2),
        "agent_subset_test": sub_m,
        "by_query_complexity": slices,
    }
    out_path = rep_dir / "b5_rewrite.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[B5 Rewrite] Done -> 4K Subset R@50={sub_m['Recall@50']:.4f}, HR@50={sub_m['HR@50']:.4f}, R@10={sub_m['Recall@10']:.4f}")


if __name__ == "__main__":
    main()
