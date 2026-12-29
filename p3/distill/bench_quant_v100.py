#!/usr/bin/env python3
"""Stage 3: V100 (sm_70) quantization diagnostic: vLLM FP16 vs HF FP16 vs bitsandbytes INT4 (NF4)."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import get_system_prompt, parse_by_mode
from vllm_runner import VLLMVoltaRunner, summarize_latencies


def _build_messages(queries: List[str], schema_mode: str) -> List[List[Dict[str, str]]]:
    sys_prompt = get_system_prompt(schema_mode)
    return [
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"用户查询：{q}"}]
        for q in queries
    ]


def bench_hf(
    model_path: str,
    queries: List[str],
    schema_mode: str,
    quant_mode: str,
    warmup: int = 20,
    max_new_tokens: int = 96,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quant_mode == "bnb_int4":
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=qcfg, device_map="cuda:0"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, attn_implementation="sdpa"
        ).to("cuda:0")
    model.eval()

    msgs_all = _build_messages(queries, schema_mode)
    lat_ms, out_toks, parse_oks = [], [], []

    with torch.inference_mode():
        for i, (q, msgs) in enumerate(zip(queries, msgs_all)):
            prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer([prompt], return_tensors="pt").to("cuda:0")
            plen = enc.input_ids.shape[1]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i < warmup:
                continue
            new_ids = gen[0, plen:]
            txt = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            _, ok = parse_by_mode(txt, q, schema_mode)
            lat_ms.append(dt)
            out_toks.append(int(new_ids.numel()))
            parse_oks.append(ok)

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    stats = summarize_latencies(lat_ms)
    total_sec = sum(lat_ms) / 1000.0
    return {
        "backend": f"hf_{quant_mode}",
        "model_path": model_path,
        "schema_mode": schema_mode,
        "n_measured": len(lat_ms),
        "peak_vram_mb": round(peak_mb, 1),
        "avg_out_tokens": round(float(np.mean(out_toks)), 2),
        "tok_per_sec": round(sum(out_toks) / max(total_sec, 1e-6), 2),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        **stats,
    }


def bench_vllm(
    model_path: str,
    queries: List[str],
    schema_mode: str,
    warmup: int = 20,
    max_new_tokens: int = 96,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    runner = VLLMVoltaRunner(model_path=model_path, dtype="float16", enable_prefix_caching=False)
    msgs_all = _build_messages(queries, schema_mode)
    lat_ms, ttft_ms, out_toks, parse_oks = [], [], [], []

    for i, (q, msgs) in enumerate(zip(queries, msgs_all)):
        r = runner.generate_single_timed(msgs, max_new_tokens=max_new_tokens)
        if i < warmup:
            continue
        _, ok = parse_by_mode(r["text"], q, schema_mode)
        lat_ms.append(r["total_ms"])
        ttft_ms.append(r["ttft_ms"])
        out_toks.append(r["out_tokens"])
        parse_oks.append(ok)

    # Also measure batched throughput (Protocol A)
    _, _, _, batch_sec = runner.generate_batch(msgs_all[warmup:], max_new_tokens=max_new_tokens)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    runner.shutdown()

    stats = summarize_latencies(lat_ms)
    ttft_stats = summarize_latencies(ttft_ms)
    total_sec = sum(lat_ms) / 1000.0
    return {
        "backend": "vllm_fp16_xformers",
        "model_path": model_path,
        "schema_mode": schema_mode,
        "n_measured": len(lat_ms),
        "peak_vram_mb": round(peak_mb, 1),
        "avg_out_tokens": round(float(np.mean(out_toks)), 2),
        "tok_per_sec": round(sum(out_toks) / max(total_sec, 1e-6), 2),
        "batch_amortized_ms_per_q": round(batch_sec * 1000.0 / max(len(lat_ms), 1), 2),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        "ttft_mean_ms": ttft_stats["mean_ms"],
        "ttft_p50_ms": ttft_stats["p50_ms"],
        **stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-sessions", default="data/processed/agent_subset_test_sessions.parquet")
    parser.add_argument("--models", nargs="+", required=True, help="Pairs like tag:path:schema_mode")
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out-json", default="runs/phase6_distill/reports/v100_quant_diagnostic.json")
    parser.add_argument("--skip-bnb", action="store_true")
    args = parser.parse_args()

    df = pd.read_parquet(args.test_sessions, columns=["query"]).head(args.n_queries + args.warmup)
    queries = df["query"].fillna("").tolist()

    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    results = []

    for spec in args.models:
        tag, path, schema_mode = spec.split(":")
        max_new = 96 if schema_mode == "compact" else 160
        print(f"[QuantBench] {tag} ({schema_mode}) -> vLLM FP16...", flush=True)
        r_vllm = bench_vllm(path, queries, schema_mode, warmup=args.warmup, max_new_tokens=max_new)
        r_vllm["model_tag"] = tag
        results.append(r_vllm)

        print(f"[QuantBench] {tag} ({schema_mode}) -> HF FP16...", flush=True)
        r_hf = bench_hf(path, queries, schema_mode, "fp16", warmup=args.warmup, max_new_tokens=max_new)
        r_hf["model_tag"] = tag
        results.append(r_hf)

        if not args.skip_bnb:
            try:
                print(f"[QuantBench] {tag} ({schema_mode}) -> HF bitsandbytes INT4 (NF4)...", flush=True)
                r_int4 = bench_hf(path, queries, schema_mode, "bnb_int4", warmup=args.warmup, max_new_tokens=max_new)
                r_int4["model_tag"] = tag
                results.append(r_int4)
            except Exception as e:
                results.append({"model_tag": tag, "backend": "hf_bnb_int4", "error": str(e)})

    out = {
        "gpu_name": gpu_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "marlin_int4_supported": cap[0] >= 8,
        "flash_attn2_supported": cap[0] >= 8,
        "bf16_supported": cap[0] >= 8,
        "n_measured": args.n_queries,
        "warmup": args.warmup,
        "results": results,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        if "error" in r:
            print(f"  {r['model_tag']} | {r['backend']}: ERROR {r['error']}", flush=True)
        else:
            print(
                f"  {r['model_tag']} | {r['backend']}: mean={r['mean_ms']}ms, P50={r['p50_ms']}ms, "
                f"P95={r['p95_ms']}ms, tok/s={r['tok_per_sec']}, parse_ok={r['parse_ok_rate']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
