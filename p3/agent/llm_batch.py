#!/usr/bin/env python3
"""Batch LLM inference helper using native transformers FP16 (no vLLM required)."""
import json
import os
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _llm_worker(
    rank: int,
    model_path: str,
    messages_slice: List[List[Dict[str, str]]],
    batch_size: int,
    max_input_len: int,
    max_new_tokens: int,
    out_json: str,
    tag: str,
):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16).to(device)
    model.eval()

    outputs, in_toks, out_toks, elapsed = generate_loaded(
        model, tokenizer, device, messages_slice, batch_size, max_input_len, max_new_tokens, tag, rank
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "outputs": outputs,
                "in_tokens": in_toks,
                "out_tokens": out_toks,
                "elapsed": elapsed,
            },
            f,
            ensure_ascii=False,
        )


def generate_loaded(model, tokenizer, device, messages_slice, batch_size, max_input_len,
                    max_new_tokens, tag, rank=0):
    """Share the Phase 2 decoding path with a persistent single-GPU worker."""
    outputs, in_toks, out_toks = [], [], []
    n = len(messages_slice)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            batch_msgs = messages_slice[s : s + batch_size]
            prompts = [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in batch_msgs
            ]
            enc = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=max_input_len,
                return_tensors="pt",
            ).to(device)
            prompt_len = enc.input_ids.shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = gen[:, prompt_len:]
            texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for txt, am, oids in zip(texts, enc.attention_mask, new_tokens):
                outputs.append(txt.strip())
                in_toks.append(int(am.sum().item()))
                out_toks.append(int((oids != tokenizer.pad_token_id).sum().item()))
            if (s // batch_size) % 10 == 0 or s + batch_size >= n:
                spd = min(s + batch_size, n) / max(time.time() - t0, 1e-6)
                print(
                    f"  [{tag} GPU {rank}] {min(s + batch_size, n):,}/{n:,} "
                    f"({spd:.1f} q/s, {time.time() - t0:.1f}s)",
                    flush=True,
                )

    return outputs, in_toks, out_toks, time.time() - t0


def batch_generate_dual_gpu(
    model_path: str,
    messages_list: List[List[Dict[str, str]]],
    batch_size: int = 48,
    max_input_len: int = 768,
    max_new_tokens: int = 180,
    tag: str = "LLM",
) -> Tuple[List[str], List[int], List[int], float]:
    """Run deterministic chat generation across all visible GPUs using spawn workers."""
    n = len(messages_list)
    if n == 0:
        return [], [], [], 0.0

    n_gpus = max(1, torch.cuda.device_count())
    # For very small batches (e.g., smoke test), use 1 GPU to avoid double model load overhead
    use_gpus = 1 if n <= batch_size else n_gpus
    splits = np.array_split(np.arange(n), use_gpus)

    tmp_dir = Path(tempfile.mkdtemp(prefix="p3_llm_"))
    part_jsons = [str(tmp_dir / f"part_{r}.json") for r in range(use_gpus)]

    t0 = time.time()
    ctx = get_context("spawn")
    procs = []
    for r in range(use_gpus):
        if len(splits[r]) == 0:
            continue
        s_i, e_i = int(splits[r][0]), int(splits[r][-1]) + 1
        p = ctx.Process(
            target=_llm_worker,
            args=(
                r,
                model_path,
                messages_list[s_i:e_i],
                batch_size,
                max_input_len,
                max_new_tokens,
                part_jsons[r],
                tag,
            ),
        )
        p.start()
        procs.append((r, p))

    for r, p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"[{tag}] GPU {r} worker exited with code {p.exitcode}")

    elapsed = time.time() - t0
    outputs, in_toks, out_toks = [], [], []
    for r, _ in procs:
        with open(part_jsons[r], "r", encoding="utf-8") as f:
            d = json.load(f)
        outputs.extend(d["outputs"])
        in_toks.extend(d["in_tokens"])
        out_toks.extend(d["out_tokens"])
        Path(part_jsons[r]).unlink(missing_ok=True)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    return outputs, in_toks, out_toks, elapsed
