#!/usr/bin/env python3
"""Stage 3: V100 (sm_70) Volta-safe vLLM wrapper (FP16 + Prefix Caching + XFORMERS)."""
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

# Enforce Volta sm_70 compatibility before importing vllm
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def format_chat_prompts(tokenizer, messages_list: List[List[Dict[str, str]]]) -> List[str]:
    return [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_list
    ]


class VLLMVoltaRunner:
    """Wrapper around vLLM LLM engine tuned for Tesla V100 32GB (sm_70)."""

    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.80,
        max_model_len: int = 1024,
        # V100 (sm_70) with vllm 0.6.4.post1 + xformers hits a Triton Ampere-only assertion
        # when enable_prefix_caching=True ("mma -> mma layout conversion is only supported on Ampere").
        enable_prefix_caching: bool = False,
        dtype: str = "float16",
    ):
        from transformers import AutoTokenizer
        from vllm import LLM

        if dtype != "float16":
            raise ValueError(f"V100 sm_70 requires float16, got dtype={dtype}")
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        self.llm = LLM(
            model=model_path,
            dtype=dtype,
            enable_prefix_caching=enable_prefix_caching,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=False,
            enforce_eager=False,
        )

    def generate_batch(
        self,
        messages_list: List[List[Dict[str, str]]],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> Tuple[List[str], List[int], List[int], float]:
        """Protocol A: Batched offline throughput generation (amortized ms/q)."""
        from vllm import SamplingParams

        if not messages_list:
            return [], [], [], 0.0
        prompts = format_chat_prompts(self.tokenizer, messages_list)
        sp = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        texts, in_toks, out_toks = [], [], []
        for o in outs:
            texts.append(o.outputs[0].text.strip())
            in_toks.append(len(o.prompt_token_ids))
            out_toks.append(len(o.outputs[0].token_ids))
        return texts, in_toks, out_toks, elapsed

    def generate_single_timed(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 128,
    ) -> Dict:
        """Protocol B: Single-request (batch_size=1) generation measuring TTFT and total decode latency."""
        from vllm import SamplingParams

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Measure TTFT using max_tokens=1 (KV prefix caching hits after warmup)
        sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
        t0 = time.perf_counter()
        self.llm.generate([prompt], sp_ttft, use_tqdm=False)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        sp_full = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        t1 = time.perf_counter()
        outs = self.llm.generate([prompt], sp_full, use_tqdm=False)
        total_ms = (time.perf_counter() - t1) * 1000.0
        o = outs[0]
        return {
            "text": o.outputs[0].text.strip(),
            "in_tokens": len(o.prompt_token_ids),
            "out_tokens": len(o.outputs[0].token_ids),
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "decode_ms": max(0.0, total_ms - ttft_ms),
        }

    def as_engine_callback(self):
        """Return a drop-in generate callback compatible with run_agentic_search.run_ours_engine."""

        def _callback(
            model_path: str,
            messages_list: List[List[Dict[str, str]]],
            batch_size: int = 48,
            max_input_len: int = 768,
            max_new_tokens: int = 180,
            tag: str = "vLLM",
        ):
            texts, in_t, out_t, elapsed = self.generate_batch(
                messages_list, max_new_tokens=max_new_tokens, temperature=0.0
            )
            spd = len(messages_list) / max(elapsed, 1e-6)
            print(f"  [{tag} vLLM] {len(messages_list):,} queries in {elapsed:.2f}s ({spd:.1f} q/s)", flush=True)
            return texts, in_t, out_t, elapsed

        return _callback

    def shutdown(self):
        import gc
        import torch
        try:
            del self.llm
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def summarize_latencies(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }
