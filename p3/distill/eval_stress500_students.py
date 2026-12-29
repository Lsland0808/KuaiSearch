#!/usr/bin/env python3
"""Phase 7 Stage 1 (P0-1): Evaluate Phase 6 distilled students on locked Stress-500.

Uses the exact saved Stress-500 parquet (data/processed/agent_outputs/stress_set_500.parquet,
300 has_price + 200 price_unknown) so results are 100% comparable with B4/B6a/B6b/Ours (7B)
from runs/aligned_eval/recall_leaderboard.json.
Runs vLLM (FP16 + XFORMERS, enable_prefix_caching=False) sequentially per student,
shuts down vLLM before initializing CatalogBackend (BGE GPU) to avoid VRAM overlap.
Also runs a strict (no-UNKNOWN, no-relax) control on the exact same student intents to
prove Three-State + Relax drives the missing-price rescue even at 1.5B/3B scale.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import get_system_prompt, parse_by_mode
from eval_bm25 import eval_metrics
from vllm_runner import VLLMVoltaRunner


def paired_session_bootstrap(a: np.ndarray, b: np.ndarray, reps: int = 10000, seed: int = 42) -> Dict:
    valid = np.isfinite(a) & np.isfinite(b)
    d = a[valid] - b[valid]
    if len(d) == 0:
        return {"n": 0, "delta": 0.0, "ci": [0.0, 0.0], "p": 1.0}
    rng = np.random.default_rng(seed)
    delta = float(np.mean(d))
    boot = []
    for s in range(0, reps, 200):
        idx = rng.integers(len(d), size=(min(200, reps - s), len(d)))
        boot.append(np.mean(d[idx], axis=1))
    arr = np.concatenate(boot)
    p = float((1 + np.sum(np.abs(arr - delta) >= abs(delta))) / (reps + 1))
    return {
        "n": int(len(d)),
        "delta": round(delta, 5),
        "ci": [round(float(np.quantile(arr, 0.025)), 5), round(float(np.quantile(arr, 0.975)), 5)],
        "p": round(p, 5),
    }


def generate_student_stress_intents(
    tag: str,
    model_path: str,
    schema_mode: str,
    queries: List[str],
    gpu_mem_util: float = 0.78,
) -> Tuple[List[Dict], List[int], List[str], float, float]:
    sys_prompt = get_system_prompt(schema_mode)
    msgs = [
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"用户查询：{q}"}]
        for q in queries
    ]
    max_new = 96 if schema_mode == "compact" else 160
    runner = VLLMVoltaRunner(
        model_path=model_path,
        dtype="float16",
        enable_prefix_caching=False,
        gpu_memory_utilization=gpu_mem_util,
    )
    texts, in_t, out_t, elapsed = runner.generate_batch(msgs, max_new_tokens=max_new, temperature=0.0)
    runner.shutdown()
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    intents, parse_oks = [], []
    for txt, oq in zip(texts, queries):
        sc, ok = parse_by_mode(txt, oq, schema_mode)
        intents.append(sc)
        parse_oks.append(ok)
    avg_out = float(np.mean(out_t)) if out_t else 0.0
    print(
        f"[Stress500 vLLM] {tag}: n={len(queries)}, {elapsed:.2f}s ({elapsed*1000/max(len(queries),1):.2f} ms/q), "
        f"parse_ok={np.mean(parse_oks):.4f}, avg_out_tok={avg_out:.2f}",
        flush=True,
    )
    return intents, parse_oks, texts, elapsed, avg_out


def per_session_recall50(preds: List[List[int]], pos_sets: List[set]) -> np.ndarray:
    vals = []
    for cands, pos in zip(preds, pos_sets):
        if not pos:
            vals.append(np.nan)
        else:
            hit = sum(1 for x in cands[:50] if int(x) in pos)
            vals.append(hit / len(pos))
    return np.asarray(vals, dtype=np.float64)


def summarize_stress(preds: List[List[int]], pos_sets: List[set], sdf: pd.DataFrame, gt_intents: List[Dict], backend) -> Dict:
    m = eval_metrics(preds, pos_sets)
    m["empty_candidate_rate"] = round(float(np.mean([1.0 if len(p) == 0 else 0.0 for p in preds])), 5)
    m.update(backend.compute_three_state_csr(preds, gt_intents, top_k=10))
    for flag, name in [(0, "anchor_has_price"), (1, "anchor_price_unknown")]:
        idxs = [i for i, v in enumerate(sdf["price_missing_anchor"]) if int(v) == flag]
        if idxs:
            m[name] = {
                "n": len(idxs),
                "Recall@50": round(eval_metrics([preds[i] for i in idxs], [pos_sets[i] for i in idxs])["Recall@50"], 4),
                "empty_rate": round(float(np.mean([1.0 if len(preds[i]) == 0 else 0.0 for i in idxs])), 4),
            }
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--students",
        nargs="+",
        default=[
            "qwen15b_compact:runs/phase6_distill/checkpoints/qwen15b_compact_fp16:compact",
            "qwen3b_compact:runs/phase6_distill/checkpoints/qwen3b_compact_fp16:compact",
        ],
    )
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--stress-parquet", default="data/processed/agent_outputs/stress_set_500.parquet")
    parser.add_argument("--ref-leaderboard", default="runs/aligned_eval/recall_leaderboard.json")
    parser.add_argument("--out-dir", default="runs/phase7_supplement")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--phase", choices=["all", "generate", "retrieve"], default="all")
    args = parser.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    st_dir = out_dir / "stress500"
    rep_dir.mkdir(parents=True, exist_ok=True)
    st_dir.mkdir(parents=True, exist_ok=True)

    sdf = pd.read_parquet(args.stress_parquet)
    if args.smoke == 0:
        assert len(sdf) == 500, f"Expected 500 stress rows, got {len(sdf)}"
        n_unk = int(sdf["price_missing_anchor"].sum())
        assert n_unk == 200, f"Expected 200 price_unknown rows, got {n_unk}"
    else:
        sdf = sdf.iloc[: args.smoke].reset_index(drop=True)

    queries = sdf["stress_query"].tolist()
    pos_sets = [set(int(x) for x in lst) for lst in sdf["pos_item_ids"]]
    gt_intents = [
        {
            "budget_min": row["gt_budget_min"],
            "budget_max": row["gt_budget_max"],
            "must_brands": [row["gt_brand"]] if row["gt_brand"] else [],
            "target_category": row["gt_category"] or "",
            "must_attrs": [],
            "soft_prefs": [],
        }
        for _, row in sdf.iterrows()
    ]

    # Phase A: Run all vLLM students first (zero BGE VRAM overlap)
    student_outputs = {}
    if args.phase in ("all", "generate"):
        for spec in args.students:
            tag, model_path, schema_mode = spec.split(":")
            intents, parse_oks, raw_texts, gen_sec, avg_out = generate_student_stress_intents(
                tag, model_path, schema_mode, queries
            )
            student_outputs[tag] = (intents, parse_oks, raw_texts, gen_sec, avg_out)
            pd.DataFrame(
                {
                    "session_id": sdf["session_id"].astype(int).tolist(),
                    "stress_query": queries,
                    "price_missing_anchor": sdf["price_missing_anchor"].astype(int).tolist(),
                    "parse_ok": parse_oks,
                    "raw_text": raw_texts,
                    "vllm_sec": [gen_sec] * len(queries),
                    "avg_out_tokens": [avg_out] * len(queries),
                    "intent_json": [json.dumps(x, ensure_ascii=False) for x in intents],
                }
            ).to_parquet(st_dir / f"stress_intents_{tag}.parquet", index=False)
        if args.phase == "generate":
            print(f"[Stress500] Phase generate finished in {time.time() - t0:.1f}s", flush=True)
            return
    else:
        for spec in args.students:
            tag = spec.split(":")[0]
            idf = pd.read_parquet(st_dir / f"stress_intents_{tag}.parquet")
            intents = [json.loads(x) for x in idf["intent_json"].tolist()]
            parse_oks = [int(x) for x in idf["parse_ok"].tolist()]
            raw_texts = idf["raw_text"].tolist()
            gen_sec = float(idf["vllm_sec"].iloc[0]) if "vllm_sec" in idf.columns else 0.0
            avg_out = float(idf["avg_out_tokens"].iloc[0]) if "avg_out_tokens" in idf.columns else 0.0
            student_outputs[tag] = (intents, parse_oks, raw_texts, gen_sec, avg_out)

    # Phase B: Load CatalogBackend (BGE + BM25 + Faiss) once and evaluate ThreeState+Relax & Strict controls
    from tools import CatalogBackend

    backend = CatalogBackend(cfg, load_retrievers=True)
    final_k = int(cfg["retrieval"]["final_top_k"])
    min_keep = int(cfg["agent"]["min_keep"])
    relax_ratio = float(cfg["agent"]["relax_price_ratio"])

    results = {}
    per_sess_r50 = {}
    for tag, (intents, parse_oks, _, gen_sec, avg_out) in student_outputs.items():
        rw_qs = [
            f"{oq} {it['rewritten_query']}" if it.get("rewritten_query") and it["rewritten_query"] != oq else oq
            for oq, it in zip(queries, intents)
        ]
        raw_cands, raw_dms, ret_sec = backend.batch_hybrid_search(rw_qs, top_k=100)

        preds_three, relax_lvls, preds_strict = [], [], []
        for cands, it, dm, ok in zip(raw_cands, intents, raw_dms, parse_oks):
            if ok == 0:
                preds_three.append(cands[:final_k])
                relax_lvls.append(4)
            else:
                ck, lv, _ = backend.relax_and_fallback(
                    cands, it, dense_scores=dm, min_keep=min_keep, target_k=final_k, price_relax_ratio=relax_ratio
                )
                preds_three.append(ck)
                relax_lvls.append(lv)
            sk, _ = backend.attribute_price_filter(cands, it, dense_scores=dm, strict_unknown_reject=True)
            preds_strict.append(sk[:final_k])

        m_three = summarize_stress(preds_three, pos_sets, sdf, gt_intents, backend)
        m_three.update(
            parse_ok_rate=round(float(np.mean(parse_oks)), 5),
            avg_out_tokens=round(avg_out, 2),
            vllm_sec=round(gen_sec, 2),
            retrieval_sec=round(ret_sec, 2),
            relax_level_counts={str(k): int(v) for k, v in pd.Series(relax_lvls).value_counts().sort_index().items()},
        )
        m_strict = summarize_stress(preds_strict, pos_sets, sdf, gt_intents, backend)
        m_strict["parse_ok_rate"] = round(float(np.mean(parse_oks)), 5)

        results[f"{tag}_ThreeState_Relax"] = m_three
        results[f"{tag}_Strict_NoUnknown_NoRelax"] = m_strict
        per_sess_r50[f"{tag}_ThreeState_Relax"] = per_session_recall50(preds_three, pos_sets)
        per_sess_r50[f"{tag}_Strict_NoUnknown_NoRelax"] = per_session_recall50(preds_strict, pos_sets)

        # Save per-session candidate lists for Stage 5 case studies
        pd.DataFrame(
            {
                "session_id": sdf["session_id"].astype(int).tolist(),
                "stress_query": queries,
                "price_missing_anchor": sdf["price_missing_anchor"].astype(int).tolist(),
                "pos_item_ids": [json.dumps([int(x) for x in ps]) for ps in sdf["pos_item_ids"]],
                "relax_level": relax_lvls,
                "three_state_cands": [json.dumps([int(x) for x in p[:10]]) for p in preds_three],
                "strict_cands": [json.dumps([int(x) for x in p[:10]]) for p in preds_strict],
                "three_r50": per_sess_r50[f"{tag}_ThreeState_Relax"].tolist(),
                "strict_r50": per_sess_r50[f"{tag}_Strict_NoUnknown_NoRelax"].tolist(),
            }
        ).to_parquet(st_dir / f"stress_preds_{tag}.parquet", index=False)

    del backend

    # Load locked 7B/B4/B6a/B6b Stress-500 references
    ref_stress = json.loads(Path(args.ref_leaderboard).read_text(encoding="utf-8"))["stress_500"]
    reps = 100 if args.smoke > 0 else 10000
    boot = {}
    for spec in args.students:
        tag = spec.split(":")[0]
        boot[f"{tag}_ThreeState_minus_Strict"] = paired_session_bootstrap(
            per_sess_r50[f"{tag}_ThreeState_Relax"],
            per_sess_r50[f"{tag}_Strict_NoUnknown_NoRelax"],
            reps=reps,
        )
    if len(args.students) >= 2:
        t0_tag = args.students[0].split(":")[0]
        t1_tag = args.students[1].split(":")[0]
        boot[f"{t0_tag}_minus_{t1_tag}_ThreeState"] = paired_session_bootstrap(
            per_sess_r50[f"{t0_tag}_ThreeState_Relax"],
            per_sess_r50[f"{t1_tag}_ThreeState_Relax"],
            reps=reps,
        )

    out = {
        "note": "Phase 6 distilled students on locked Stress-500 (300 has_price + 200 price_unknown)",
        "n_queries": len(sdf),
        "elapsed_sec": round(time.time() - t0, 2),
        "students": results,
        "references": ref_stress,
        "paired_bootstrap": boot,
    }
    (rep_dir / "stress500_students.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# Phase 7 Stage 1：蒸馏学生模型在 Stress-500 多约束缺价压力集评测",
        "",
        f"> 数据集：`stress_set_500.parquet`（`n={len(sdf)}`，`has_price={int((sdf['price_missing_anchor']==0).sum())}`，`price_unknown={int((sdf['price_missing_anchor']==1).sum())}`），与 Track 1 参考基线完全同集。",
        "",
        "| 方法 | Recall@50 | HR@50 | 空候选率 | `CSR_strict@10` | `CSR_non_viol@10` | `has_price` R@50 / 空率 | `price_unknown` R@50 / 空率 | `parse_ok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def fmt_row(name, m):
        hp = m.get("anchor_has_price", {})
        uk = m.get("anchor_price_unknown", {})
        po = f"{m['parse_ok_rate']:.4f}" if "parse_ok_rate" in m else "—"
        return (
            f"| `{name}` | `{m['Recall@50']:.4f}` | `{m['HR@50']:.4f}` | `{m['empty_candidate_rate']*100:.2f}%` | "
            f"`{m['CSR_strict@10']*100:.2f}%` | `{m['CSR_non_violation@10']*100:.2f}%` | "
            f"`{hp.get('Recall@50',0):.4f} / {hp.get('empty_rate',0)*100:.2f}%` | "
            f"`{uk.get('Recall@50',0):.4f} / {uk.get('empty_rate',0)*100:.2f}%` | `{po}` |"
        )
    for rk in ("B4_Hybrid_RuleFilter", "Ours_Agentic_ThreeState_Relax", "B6a_Strict_NoUnknown_NoRelax", "B6b_NaiveReAct_NoUnknown_NoRelax"):
        if rk in ref_stress:
            lines.append(fmt_row(f"[Ref] {rk}", ref_stress[rk]))
    for sk, sm in results.items():
        lines.append(fmt_row(sk, sm))

    lines += ["", "## 同学生配对 Bootstrap（ThreeState+Relax vs Strict / 学生间对照）", "", "| 比较 | n | ΔR@50 | 95% CI | p |", "| :--- | :---: | :---: | :---: | :---: |"]
    for bk, bv in boot.items():
        lines.append(f"| `{bk}` | {bv['n']} | `{bv['delta']:+.5f}` | `[{bv['ci'][0]:+.5f}, {bv['ci'][1]:+.5f}]` | `{bv['p']:.5f}` |")
    (rep_dir / "stress500_students.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Stress500] Wrote {rep_dir / 'stress500_students.md'} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
