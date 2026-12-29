#!/usr/bin/env python3
"""Stage 2: V100 FP16 LoRA SFT distillation for Qwen2.5-1.5B / 3B with merged FP16 export & val evaluation."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import parse_by_mode


class ResponseOnlySFTDataset(Dataset):
    """Tokenize chat prompt + target assistant JSON and mask prompt tokens with -100."""

    def __init__(self, jsonl_path: Path, tokenizer, max_seq_len: int = 512, max_samples: int = 0):
        self.samples: List[Tuple[List[int], List[int]]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if max_samples > 0:
            lines = lines[:max_samples]

        eos_id = tokenizer.eos_token_id
        for line in lines:
            rec = json.loads(line)
            prompt_msgs = [
                {"role": "system", "content": rec["system"]},
                {"role": "user", "content": rec["user"]},
            ]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            r_ids = tokenizer.encode(rec["assistant"], add_special_tokens=False) + [eos_id]
            input_ids = (p_ids + r_ids)[:max_seq_len]
            labels = ([-100] * len(p_ids) + r_ids)[:max_seq_len]
            if any(x != -100 for x in labels):
                self.samples.append((input_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x[0]) for x in batch)
        # Pad to multiple of 8 for V100 Tensor Core efficiency
        max_len = int(math.ceil(max_len / 8) * 8)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, (ids, lbls) in enumerate(batch):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbls, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


def _set_f1(pred_list: List[str], gold_list: List[str]) -> float:
    ps = set(str(x).strip().lower() for x in (pred_list or []) if str(x).strip())
    gs = set(str(x).strip().lower() for x in (gold_list or []) if str(x).strip())
    if not ps and not gs:
        return 1.0
    if not ps or not gs:
        return 0.0
    inter = len(ps & gs)
    if inter == 0:
        return 0.0
    return 2.0 * inter / (len(ps) + len(gs))


def _char_f1(pred: str, gold: str) -> float:
    ps = [c for c in str(pred or "").lower() if not c.isspace()]
    gs = [c for c in str(gold or "").lower() if not c.isspace()]
    if not ps and not gs:
        return 1.0
    if not ps or not gs:
        return 0.0
    from collections import Counter
    pc, gc = Counter(ps), Counter(gs)
    inter = sum((pc & gc).values())
    if inter == 0:
        return 0.0
    return 2.0 * inter / (len(ps) + len(gs))


def _budget_em(pred: Dict, gold: Dict) -> int:
    def _norm(v):
        if v is None:
            return None
        return round(float(v), 2)
    return int(_norm(pred.get("budget_min")) == _norm(gold.get("budget_min")) and _norm(pred.get("budget_max")) == _norm(gold.get("budget_max")))


@torch.inference_mode()
def evaluate_on_val(
    model,
    tokenizer,
    val_jsonl: Path,
    schema_mode: str,
    device: str,
    batch_size: int = 48,
    max_new_tokens: int = 160,
    max_samples: int = 0,
) -> Dict:
    model.eval()
    tokenizer.padding_side = "left"
    rows = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if max_samples > 0:
        rows = rows[:max_samples]

    parse_oks, comp_ems, cat_ems, bud_ems, bud_pres_tp, bud_pres_fp, bud_pres_fn = [], [], [], [], 0, 0, 0
    brand_f1s, attr_f1s, rq_f1s, out_toks = [], [], [], []
    t0 = time.time()

    for s in range(0, len(rows), batch_size):
        batch = rows[s : s + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        enc = tokenizer(prompts, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
        plen = enc.input_ids.shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tok = gen[:, plen:]
        texts = tokenizer.batch_decode(new_tok, skip_special_tokens=True)
        for rec, txt, oids in zip(batch, texts, new_tok):
            pred, ok = parse_by_mode(txt.strip(), rec["query"], schema_mode)
            gold = rec["intent"]
            parse_oks.append(ok)
            out_toks.append(int((oids != tokenizer.pad_token_id).sum().item()))
            comp_ems.append(int(pred["complexity"] == gold.get("complexity")))
            cat_ems.append(int((pred["target_category"] or "") == (gold.get("target_category") or "")))
            bud_ems.append(_budget_em(pred, gold))
            pb = int(pred["has_explicit_budget"])
            gb = int(gold.get("has_explicit_budget", 0))
            if pb == 1 and gb == 1:
                bud_pres_tp += 1
            elif pb == 1 and gb == 0:
                bud_pres_fp += 1
            elif pb == 0 and gb == 1:
                bud_pres_fn += 1
            brand_f1s.append(_set_f1(pred["must_brands"], gold.get("must_brands", [])))
            attr_f1s.append(_set_f1(pred["must_attrs"], gold.get("must_attrs", [])))
            rq_f1s.append(_char_f1(pred["rewritten_query"], gold.get("rewritten_query", rec["query"])))

    bud_f1 = (
        2 * bud_pres_tp / (2 * bud_pres_tp + bud_pres_fp + bud_pres_fn)
        if (2 * bud_pres_tp + bud_pres_fp + bud_pres_fn) > 0
        else 1.0
    )
    elapsed = time.time() - t0
    return {
        "val_n": len(rows),
        "val_eval_sec": round(elapsed, 2),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        "avg_out_tokens": round(float(np.mean(out_toks)), 2),
        "complexity_acc": round(float(np.mean(comp_ems)), 5),
        "target_category_em": round(float(np.mean(cat_ems)), 5),
        "budget_exact_match": round(float(np.mean(bud_ems)), 5),
        "budget_presence_f1": round(float(bud_f1), 5),
        "must_brands_f1": round(float(np.mean(brand_f1s)), 5),
        "must_attrs_f1": round(float(np.mean(attr_f1s)), 5),
        "rewritten_query_char_f1": round(float(np.mean(rq_f1s)), 5),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--schema-mode", choices=["full", "compact"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--data-dir", default="runs/phase6_distill/data")
    parser.add_argument("--out-dir", default="runs/phase6_distill")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--val-max-samples", type=int, default=500, help="0 = full val (3490)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints" / f"{args.tag}_fp16"
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"train_{args.tag}.json"
    done_stamp = ckpt_dir / ".done"

    if args.resume and done_stamp.exists() and rep_path.exists():
        print(f"[Stage 2 {args.tag}] Already complete, skipping (--resume).", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    data_dir = Path(args.data_dir)
    tr_jsonl = data_dir / f"{args.schema_mode}_schema_train.jsonl"
    va_jsonl = data_dir / f"{args.schema_mode}_schema_val.jsonl"

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_tr = 200 if args.smoke else 0
    max_va = 50 if args.smoke else args.val_max_samples
    epochs = 1 if args.smoke else args.epochs

    print(f"[Stage 2 {args.tag}] Loading dataset ({tr_jsonl})...", flush=True)
    tr_ds = ResponseOnlySFTDataset(tr_jsonl, tokenizer, max_seq_len=args.max_seq_len, max_samples=max_tr)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )

    print(f"[Stage 2 {args.tag}] Loading base model FP16 from {args.model_path}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Stage 2 {args.tag}] Trainable params: {trainable:,} / {total_params:,} ({100*trainable/total_params:.2f}%)",
        flush=True,
    )

    # Keep LoRA params in FP32 for stable FP16 mixed-precision optimization on V100
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.05)), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    t_train = time.time()
    loss_history = []
    global_step = 0
    model.train()

    for ep in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for step_idx, batch in enumerate(tr_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[{args.tag}] Non-finite loss at ep={ep} step={step_idx}: {loss.item()}")
            scaler.scale(loss).backward()
            ep_loss += float(loss.item()) * args.grad_accum
            if step_idx % args.grad_accum == 0 or step_idx == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 50 == 0 or global_step == total_steps or args.smoke:
                    avg_l = ep_loss / step_idx
                    print(
                        f"  [{args.tag}] ep={ep}/{epochs} step={global_step}/{total_steps} "
                        f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_train:.1f}s",
                        flush=True,
                    )
        loss_history.append(round(ep_loss / max(len(tr_loader), 1), 5))

    train_sec = time.time() - t_train
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    # Merge LoRA into FP16 base model and save standalone checkpoint
    print(f"[Stage 2 {args.tag}] Merging LoRA and saving FP16 checkpoint to {ckpt_dir}...", flush=True)
    model.config.use_cache = True
    merged_model = model.merge_and_unload()
    merged_model = merged_model.to(torch.float16)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(ckpt_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(ckpt_dir))

    # Evaluate merged FP16 model on validation split
    print(f"[Stage 2 {args.tag}] Evaluating on val ({max_va or 'full'})...", flush=True)
    max_new = 96 if args.schema_mode == "compact" else 160
    val_metrics = evaluate_on_val(
        merged_model,
        tokenizer,
        va_jsonl,
        args.schema_mode,
        device=device,
        batch_size=32 if args.smoke else 48,
        max_new_tokens=max_new,
        max_samples=max_va,
    )

    report = {
        "tag": args.tag,
        "base_model": args.model_path,
        "schema_mode": args.schema_mode,
        "merged_checkpoint": str(ckpt_dir),
        "smoke": args.smoke,
        "epochs": epochs,
        "train_samples": len(tr_ds),
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": trainable,
        "total_params": total_params,
        "loss_history": loss_history,
        "train_sec": round(train_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "val_metrics": val_metrics,
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    done_stamp.write_text(json.dumps({"train_sec": report["train_sec"]}, indent=2), encoding="utf-8")
    print(
        f"[Stage 2 {args.tag}] DONE in {train_sec:.1f}s (peak VRAM {peak_vram_mb:.0f} MiB) | "
        f"val parse_ok={val_metrics['parse_ok_rate']:.4f}, out_tok={val_metrics['avg_out_tokens']}, "
        f"cat_em={val_metrics['target_category_em']:.4f}, bud_em={val_metrics['budget_exact_match']:.4f}, "
        f"brand_f1={val_metrics['must_brands_f1']:.4f}, attr_f1={val_metrics['must_attrs_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
