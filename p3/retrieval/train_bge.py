#!/usr/bin/env python3
"""Phase 1 Step 2a (B2): Fine-tune BGE-base-zh-v1.5 on KuaiSearch-Lite with InfoNCE (optional DDP)."""
import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


STOP_PLACEHOLDERS = {"", "UNKNOWN", "无品牌", "None", "null"}


def build_item_text_map(proc_dir: Path):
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
    ids = tbl["item_id"].to_numpy(zero_copy_only=False)
    titles = tbl["item_title"].to_pylist()
    brands = tbl["brand_name"].to_pylist()
    c1s = tbl["category_level1_name"].to_pylist()
    c2s = tbl["category_level2_name"].to_pylist()
    c3s = tbl["category_level3_name"].to_pylist()
    mp = {}
    for iid, t, b, c1, c2, c3 in zip(ids, titles, brands, c1s, c2s, c3s):
        parts = [t or ""]
        for x in (b, c1, c2, c3):
            if x and x not in STOP_PLACEHOLDERS:
                parts.append(x)
        mp[int(iid)] = " ".join(parts)
    return mp


def build_train_pairs(proc_dir: Path, max_pairs: int, seed: int):
    t0 = time.time()
    item_text = build_item_text_map(proc_dir)
    df = pq.read_table(
        proc_dir / "recall_clean.parquet",
        columns=["query", "clicked_item_ids", "purchased_item_ids", "split"],
    ).to_pandas()
    df = df[df["split"] == "train"]
    pairs = []
    for q, ck, pu in zip(df["query"], df["clicked_item_ids"], df["purchased_item_ids"]):
        if not q:
            continue
        pos = set()
        if ck is not None:
            pos.update(int(x) for x in ck)
        if pu is not None:
            pos.update(int(x) for x in pu)
        for iid in pos:
            txt = item_text.get(iid)
            if txt:
                pairs.append((q, txt))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    if max_pairs > 0 and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    print(f"[B2 Train] Built {len(pairs):,} (query, pos_item) pairs in {time.time()-t0:.1f}s", flush=True)
    return pairs


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def all_gather_with_grad(t: torch.Tensor):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return t
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(t) for _ in range(world_size)]
    dist.all_gather(gathered, t)
    gathered[rank] = t  # preserve local gradient
    return torch.cat(gathered, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    seed = int(cfg["seed"])
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    bcfg = cfg["bge_ft"]
    base_model = bcfg["base_model"]
    out_dir = Path(bcfg["output_dir"])
    epochs = int(bcfg["epochs"])
    bs = int(bcfg["per_gpu_batch_size"])
    lr = float(bcfg["lr"])
    wd = float(bcfg["weight_decay"])
    temp = float(bcfg["temperature"])
    max_q = int(bcfg["max_query_len"])
    max_d = int(bcfg["max_doc_len"])
    max_pairs = int(bcfg["max_train_pairs"])

    pairs = build_train_pairs(proc_dir, max_pairs=max_pairs, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModel.from_pretrained(base_model, torch_dtype=torch.float32).to(device)
    # Pooler is unused when taking last_hidden_state[:, 0]; freeze it so DDP has zero unused parameters.
    for name, param in model.named_parameters():
        if "pooler" in name:
            param.requires_grad = False
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    ds = PairDataset(pairs)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True, drop_last=True) if world_size > 1 else None

    def collate(batch):
        qs = [x[0][:max_q] for x in batch]
        ds_txt = [x[1] for x in batch]
        enc = tokenizer(qs + ds_txt, padding=True, truncation=True, max_length=max_d, return_tensors="pt")
        return enc, len(batch)

    loader = DataLoader(
        ds,
        batch_size=bs,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate,
    )

    total_steps = len(loader) * epochs
    warmup_steps = int(total_steps * float(bcfg["warmup_ratio"]))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    if is_main:
        print(f"[B2 Train] world_size={world_size}, per_gpu_bs={bs} (global={bs*world_size}), "
              f"steps/ep={len(loader):,}, total_steps={total_steps:,}", flush=True)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        running_loss = 0.0
        for step, (enc, cur_bs) in enumerate(loader, 1):
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}

            with torch.amp.autocast("cuda", enabled=False):
                out_emb = F.normalize(model(**enc).last_hidden_state[:, 0], p=2, dim=-1)
                q_emb, d_emb = out_emb[:cur_bs], out_emb[cur_bs:]
                all_q = all_gather_with_grad(q_emb)
                all_d = all_gather_with_grad(d_emb)
                logits = (all_q @ all_d.T) / temp
                labels = torch.arange(logits.size(0), device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

            if is_main and (step % 200 == 0 or step == len(loader)):
                avg_l = running_loss / step
                print(f"  [Ep {ep}/{epochs}] step {step}/{len(loader)} | loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s", flush=True)

    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(f"[B2 Train] Saved fine-tuned BGE model to {out_dir} in {time.time()-t0:.1f}s", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
