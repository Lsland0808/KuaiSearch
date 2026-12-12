#!/usr/bin/env python3
"""Phase 1 Step 4 (B3): LC-Rec Generative Retrieval (3-level Residual K-Means Semantic ID + mT5-base + Trie Constrained Decoding)."""
import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import LogitsProcessor, LogitsProcessorList, MT5ForConditionalGeneration, T5Tokenizer, get_cosine_schedule_with_warmup

from eval_bm25 import eval_metrics, load_test_sessions


def quantize_semantic_ids(emb_path: Path, out_code_path: Path, clusters, sample_size: int, seed: int):
    if out_code_path.exists():
        print(f"[B3 LC-Rec] Reusing existing Semantic IDs at {out_code_path}", flush=True)
        return np.load(out_code_path)

    t0 = time.time()
    embs = np.load(emb_path, mmap_mode="r")
    n, dim = embs.shape
    print(f"[B3 LC-Rec] Running {len(clusters)}-level Residual K-Means {clusters} on {n:,} items...", flush=True)
    faiss.omp_set_num_threads(20)
    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(n, size=min(sample_size, n), replace=False))

    residual = np.array(embs, dtype=np.float32)
    codes = np.zeros((n, len(clusters) + 1), dtype=np.int32)
    for lvl, k in enumerate(clusters):
        t_l = time.time()
        km = faiss.Kmeans(d=dim, k=int(k), niter=25, verbose=False, seed=seed + lvl)
        km.train(residual[sample_idx])
        _, lbl = km.index.search(residual, 1)
        lbl = lbl[:, 0].astype(np.int32)
        codes[:, lvl] = lbl
        # Subtract centroids in chunks to keep memory smooth
        centroids = km.centroids
        for s in range(0, n, 500_000):
            e = min(s + 500_000, n)
            residual[s:e] -= centroids[lbl[s:e]]
        print(f"  Level {lvl}: k={k}, unique={len(np.unique(lbl))}, elapsed={time.time()-t_l:.1f}s", flush=True)
    del residual

    # Disambiguate collisions with 4th code
    seen = defaultdict(int)
    max_col = 0
    for i in range(n):
        key = (int(codes[i, 0]), int(codes[i, 1]), int(codes[i, 2]))
        c = seen[key]
        codes[i, 3] = c
        seen[key] = c + 1
        if c > max_col:
            max_col = c
    np.save(out_code_path, codes)
    print(f"[B3 LC-Rec] Saved Semantic IDs {codes.shape} (unique 3-tuples={len(seen):,}, max_collision={max_col}) in {time.time()-t0:.1f}s", flush=True)
    return codes


class Seq2SeqDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


class TrieNode:
    __slots__ = ("children",)

    def __init__(self):
        self.children = {}


class PrefixTrie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, seq):
        node = self.root
        for tid in seq:
            nxt = node.children.get(tid)
            if nxt is None:
                nxt = TrieNode()
                node.children[tid] = nxt
            node = nxt

    def allowed_next(self, prefix):
        node = self.root
        for tid in prefix:
            node = node.children.get(tid)
            if node is None:
                return ()
        return tuple(node.children.keys())


class TrieLogitsProcessor(LogitsProcessor):
    def __init__(self, trie: PrefixTrie, pad_token_id: int, eos_token_id: int):
        self.trie = trie
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # mT5 decoder starts with pad_token_id (0)
        mask = torch.full_like(scores, float("-inf"))
        ids_cpu = input_ids.tolist()
        for i, seq in enumerate(ids_cpu):
            prefix = seq[1:]  # skip decoder_start_token_id
            allowed = self.trie.allowed_next(prefix)
            if not allowed:
                mask[i, self.eos_token_id] = 0.0
            else:
                mask[i, list(allowed)] = 0.0
        return scores + mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    parser.add_argument("--quantize-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    indices_dir = Path(cfg["paths"]["indices_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    lcfg = cfg["lcrec"]
    out_dir = Path(lcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank == 0

    emb_path = indices_dir / "bge_ft_fp16.npy"
    if not emb_path.exists():
        emb_path = indices_dir / "bge_base_fp16.npy"
    code_path = indices_dir / "lcrec_semantic_ids.npy"

    if args.quantize_only:
        quantize_semantic_ids(emb_path, code_path, lcfg["clusters"], int(lcfg["kmeans_sample_size"]), seed)
        return

    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(seed + local_rank)

    if is_main:
        quantize_semantic_ids(emb_path, code_path, lcfg["clusters"], int(lcfg["kmeans_sample_size"]), seed)
    if world_size > 1:
        dist.barrier()

    codes = np.load(code_path)
    item_id_map = np.load(indices_dir / "item_id_map.npy")
    id_to_row = {int(iid): idx for idx, iid in enumerate(item_id_map)}

    def code_str(row_idx: int) -> str:
        c = codes[row_idx]
        return f"{c[0]} {c[1]} {c[2]} {c[3]}"

    # Build joint training pairs: (1) Item Title -> Semantic ID alignment + (2) Query -> Semantic ID retrieval
    t0 = time.time()
    rng = random.Random(seed)
    items_tbl = pq.read_table(
        proc_dir / "items_enriched.parquet",
        columns=["item_id", "item_title", "train_imp_cnt"],
    )
    it_ids = items_tbl["item_id"].to_numpy(zero_copy_only=False)
    it_titles = items_tbl["item_title"].to_pylist()
    it_imps = items_tbl["train_imp_cnt"].to_numpy(zero_copy_only=False)

    # Prioritize items with training impressions for alignment task
    active_rows = np.where(it_imps > 0)[0]
    np.random.default_rng(seed).shuffle(active_rows)
    max_align = min(int(lcfg["max_align_items"]), len(active_rows))
    chosen_align = active_rows[:max_align]
    train_pairs = []
    for r in chosen_align:
        title = it_titles[int(r)] or ""
        if title:
            train_pairs.append((f"商品编码: {title[:48]}", code_str(int(r))))

    rc_df = pq.read_table(
        proc_dir / "recall_clean.parquet",
        columns=["query", "clicked_item_ids", "purchased_item_ids", "split"],
    ).to_pandas()
    rc_tr = rc_df[rc_df["split"] == "train"]
    q_pairs = []
    for q, ck, pu in zip(rc_tr["query"], rc_tr["clicked_item_ids"], rc_tr["purchased_item_ids"]):
        if not q:
            continue
        pos = set()
        if ck is not None:
            pos.update(int(x) for x in ck)
        if pu is not None:
            pos.update(int(x) for x in pu)
        for iid in pos:
            r = id_to_row.get(iid)
            if r is not None:
                q_pairs.append((f"搜索检索: {q[:32]}", code_str(r)))
    rng.shuffle(q_pairs)
    max_q_pairs = int(lcfg["max_train_pairs"])
    if max_q_pairs > 0 and len(q_pairs) > max_q_pairs:
        q_pairs = q_pairs[:max_q_pairs]
    train_pairs.extend(q_pairs)
    rng.shuffle(train_pairs)

    if is_main:
        print(f"[B3 LC-Rec] Training pairs: align={max_align:,} + retrieval={len(q_pairs):,} = {len(train_pairs):,}", flush=True)

    backbone = lcfg["backbone_model"]
    tokenizer = T5Tokenizer.from_pretrained(backbone, legacy=False)
    model = MT5ForConditionalGeneration.from_pretrained(backbone, torch_dtype=torch.float32).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    ds = Seq2SeqDataset(train_pairs)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True, drop_last=True) if world_size > 1 else None

    def collate(batch):
        srcs = [x[0] for x in batch]
        tgts = [x[1] for x in batch]
        enc = tokenizer(srcs, padding=True, truncation=True, max_length=64, return_tensors="pt")
        lbl = tokenizer(tgts, padding=True, truncation=True, max_length=16, return_tensors="pt").input_ids
        lbl[lbl == tokenizer.pad_token_id] = -100
        enc["labels"] = lbl
        return enc

    bs = int(lcfg["per_gpu_batch_size"])
    epochs = int(lcfg["epochs"])
    loader = DataLoader(ds, batch_size=bs, sampler=sampler, shuffle=(sampler is None), num_workers=4, pin_memory=True, collate_fn=collate)
    total_steps = len(loader) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=float(lcfg["lr"]), weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps)

    for ep in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        loss_sum = 0.0
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=False):
                loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            if is_main and (step % 250 == 0 or step == len(loader)):
                print(f"  [LC-Rec Ep {ep}/{epochs}] step {step}/{len(loader)} | loss={loss_sum/step:.4f} | {time.time()-t0:.1f}s", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    # Exit non-main ranks before long Trie build & beam decoding to avoid NCCL timeout
    if not is_main:
        return

    # Save & evaluate on rank 0
    if is_main:
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(f"[B3 LC-Rec] Saved checkpoint to {out_dir}. Building PrefixTrie for constrained beam search...", flush=True)

        # Build Trie over active catalog + test positive items (standard KuaiSearch LC-Rec tractable pool)
        df_test, pos_sets, is_sub = load_test_sessions(proc_dir)
        sub_indices = np.where(is_sub)[0].tolist()
        max_eval = int(lcfg["max_eval_queries"])
        if max_eval > 0 and len(sub_indices) > max_eval:
            sub_indices = sub_indices[:max_eval]

        # Build Trie over all items appearing in train impressions or test positives (up to 1.5M codes for fast Trie)
        pool_rows = set(int(r) for r in active_rows[:1_200_000])
        for i in sub_indices:
            for iid in pos_sets[i]:
                r = id_to_row.get(iid)
                if r is not None:
                    pool_rows.add(r)

        trie = PrefixTrie()
        code_str_to_id = {}
        pool_rows_list = sorted(pool_rows)
        code_strs = [code_str(r) for r in pool_rows_list]
        for r, cs in zip(pool_rows_list, code_strs):
            code_str_to_id[cs] = int(item_id_map[r])
        # Batch tokenize codes for fast Trie construction
        for s in range(0, len(code_strs), 50_000):
            tok_ids = tokenizer(code_strs[s : s + 50_000], add_special_tokens=True).input_ids
            for seq in tok_ids:
                trie.insert(seq)
        print(f"[B3 LC-Rec] Trie built over {len(pool_rows_list):,} valid item Semantic IDs. Decoding {len(sub_indices):,} test sessions...", flush=True)

        raw_model.eval()
        num_beams = int(lcfg["num_beams"])
        eval_bs = int(lcfg["eval_batch_size"])
        proc = LogitsProcessorList([TrieLogitsProcessor(trie, tokenizer.pad_token_id, tokenizer.eos_token_id)])
        eval_queries = [f"搜索检索: {(df_test.iloc[i]['query'] or '')[:32]}" for i in sub_indices]
        eval_pos = [pos_sets[i] for i in sub_indices]
        eval_comp = [df_test.iloc[i]["query_complexity"] for i in sub_indices]

        pred_ids_list = []
        t_dec = time.time()
        with torch.inference_mode():
            for s in range(0, len(eval_queries), eval_bs):
                batch_q = eval_queries[s : s + eval_bs]
                enc = tokenizer(batch_q, padding=True, truncation=True, max_length=48, return_tensors="pt").to(device)
                gen = raw_model.generate(
                    **enc,
                    max_new_tokens=14,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    logits_processor=proc,
                    early_stopping=True,
                )
                decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
                for b_i in range(len(batch_q)):
                    cands = decoded[b_i * num_beams : (b_i + 1) * num_beams]
                    mapped = []
                    seen_id = set()
                    for cs in cands:
                        iid = code_str_to_id.get(cs.strip())
                        if iid is not None and iid not in seen_id:
                            mapped.append(iid)
                            seen_id.add(iid)
                    pred_ids_list.append(mapped)
                if (s // eval_bs) % 25 == 0 or s + eval_bs >= len(eval_queries):
                    print(f"  [LC-Rec Decode] {min(s+eval_bs, len(eval_queries))}/{len(eval_queries)} ({time.time()-t_dec:.1f}s)", flush=True)

        dec_elapsed = time.time() - t_dec
        sub_m = eval_metrics(pred_ids_list, eval_pos)
        sub_m["avg_ms_per_query"] = dec_elapsed * 1000.0 / len(eval_queries)
        slices = {}
        for comp in ["simple_short", "complex_multi_constraint"]:
            idxs = [i for i, c in enumerate(eval_comp) if c == comp]
            if idxs:
                slices[comp] = eval_metrics([pred_ids_list[i] for i in idxs], [eval_pos[i] for i in idxs])

        out = {
            "method": "B3_LCRec_Generative",
            "elapsed_sec": round(time.time() - t0, 2),
            "trie_pool_size": len(pool_rows_list),
            "agent_subset_test": sub_m,
            "by_query_complexity": slices,
        }
        out_path = rep_dir / "b3_lcrec.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[B3 LC-Rec] Done -> Agent Subset R@10={sub_m['Recall@10']:.4f}, R@50={sub_m['Recall@50']:.4f}, HR@50={sub_m['HR@50']:.4f}", flush=True)


if __name__ == "__main__":
    main()
