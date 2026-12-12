#!/usr/bin/env python3
"""Phase 2 Step 3: Independent 500-Query Hard Multi-Constraint Stress Set (Reported Separately from Native Test Set)."""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))

from eval_bm25 import eval_metrics
from eval_hybrid import apply_price_rule_filter
from llm_batch import batch_generate_dual_gpu
from run_agentic_search import run_ours_engine
from schema import INTENT_SYSTEM_PROMPT, STOP_PLACEHOLDERS, parse_intent_schema
from tools import CatalogBackend


def build_stress_queries(proc_dir: Path, backend: CatalogBackend, num_queries: int, seed: int) -> pd.DataFrame:
    """
    Construct a hard multi-constraint stress test set from real test positive items:
      - 60% items with known price -> query includes explicit budget range + brand/category + colloquial phrasing
      - 40% items with price_missing=1 (UNKNOWN) -> query includes explicit budget + category/brand
        (specifically stress-tests three-state UNKNOWN protection vs naive hard rejection!)
    """
    df = pq.read_table(proc_dir / "agent_subset_test_sessions.parquet").to_pandas()
    rng = random.Random(seed)
    known_rows, unknown_rows = [], []

    for _, row in df.iterrows():
        q = (row["query"] or "").strip()
        if not q:
            continue
        pos = set()
        if row["clicked_item_ids"] is not None:
            pos.update(int(x) for x in row["clicked_item_ids"])
        if row["purchased_item_ids"] is not None:
            pos.update(int(x) for x in row["purchased_item_ids"])
        if not pos:
            continue

        for iid in pos:
            r = backend.id_to_row.get(iid)
            if r is None:
                continue
            cat = backend.cat3[r] or backend.cat2[r] or backend.cat1[r] or ""
            brand = backend.brands[r] or ""
            if brand in STOP_PLACEHOLDERS:
                brand = ""
            if cat in STOP_PLACEHOLDERS:
                cat = ""
            if not cat and not brand:
                continue
            p_miss = int(backend.price_missing[r])
            price = float(backend.prices[r]) if (p_miss == 0 and not np.isnan(backend.prices[r])) else None
            rec = {
                "session_id": int(row["session_id"]),
                "orig_query": q,
                "pos_item_ids": sorted(pos),
                "anchor_item_id": iid,
                "brand": brand,
                "category": cat,
                "price_yuan": price,
                "price_missing": 1 if price is None else 0,
            }
            if price is not None and 5.0 <= price <= 5000.0:
                known_rows.append(rec)
            elif price is None:
                unknown_rows.append(rec)
            break

    rng.shuffle(known_rows)
    rng.shuffle(unknown_rows)
    n_known = min(int(num_queries * 0.6), len(known_rows))
    n_unk = min(num_queries - n_known, len(unknown_rows))
    chosen = known_rows[:n_known] + unknown_rows[:n_unk]
    rng.shuffle(chosen)

    records = []
    for rec in chosen:
        cat = rec["category"]
        brand = rec["brand"]
        oq = rec["orig_query"]
        if rec["price_missing"] == 0:
            p = rec["price_yuan"]
            lo = max(1, int(round(p * 0.75)))
            hi = int(round(p * 1.25)) + 5
            budget_phrase = f"预算{lo}到{hi}元"
            gt_bmin, gt_bmax = float(lo), float(hi)
        else:
            # Realistic budget constraint on a price-missing item -> naive filter drops it, three-state preserves it!
            hi = rng.choice([100, 200, 300, 500])
            budget_phrase = f"{hi}元以内"
            gt_bmin, gt_bmax = 0.0, float(hi)

        parts = [budget_phrase]
        if brand:
            parts.append(f"想要{brand}牌子的")
        parts.append(oq if len(oq) <= 18 else oq[:18])
        if cat and cat not in oq:
            parts.append(cat)
        stress_q = "，".join(parts[:2]) + " " + " ".join(parts[2:])
        records.append(
            {
                "session_id": rec["session_id"],
                "stress_query": stress_q.strip(),
                "orig_query": oq,
                "pos_item_ids": rec["pos_item_ids"],
                "price_missing_anchor": rec["price_missing"],
                "gt_budget_min": gt_bmin,
                "gt_budget_max": gt_bmax,
                "gt_brand": brand,
                "gt_category": cat,
            }
        )
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(cfg["paths"]["agent_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    n_target = args.smoke if args.smoke > 0 else int(cfg["stress_set"]["num_queries"])
    seed = int(cfg["stress_set"]["seed"])
    final_k = int(cfg["retrieval"]["final_top_k"])

    backend = CatalogBackend(cfg, load_retrievers=True)
    sdf = build_stress_queries(proc_dir, backend, num_queries=n_target, seed=seed)
    if args.smoke == 0:
        sdf.to_parquet(out_dir / "stress_set_500.parquet", index=False)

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
    print(
        f"[Stress Set] Built {len(sdf)} hard multi-constraint queries "
        f"(price_missing_anchor={int(sdf['price_missing_anchor'].sum())})",
        flush=True,
    )

    # 1. B4 (Hybrid + deterministic price rule filter)
    b4_raw, b4_dms, _ = backend.batch_hybrid_search(queries, top_k=100)
    valid = (backend.price_missing == 0) & (~np.isnan(backend.prices))
    price_map = dict(zip(backend.item_ids[valid].tolist(), backend.prices[valid].tolist()))
    b4_preds = [apply_price_rule_filter(c, q, price_map, min_keep=final_k)[:final_k] for c, q in zip(b4_raw, queries)]

    # 2. B6a (Fixed Workflow, strict_unknown_reject=True, NO relaxation)
    backend.unload_bge_gpu()
    msgs = [
        [{"role": "system", "content": INTENT_SYSTEM_PROMPT}, {"role": "user", "content": f"用户查询：{q}"}]
        for q in queries
    ]
    raw_it, _, _, _ = batch_generate_dual_gpu(
        cfg["models"]["llm_model"],
        msgs,
        batch_size=int(cfg["llm"]["batch_size"]),
        max_input_len=int(cfg["llm"]["max_input_len"]),
        max_new_tokens=int(cfg["llm"]["intent_max_new_tokens"]),
        tag="Stress-B6a",
    )
    parsed_it = [parse_intent_schema(r, q)[0] for r, q in zip(raw_it, queries)]
    rw_qs = [f"{q} {it['rewritten_query']}" for q, it in zip(queries, parsed_it)]
    b6a_raw, b6a_dms, _ = backend.batch_hybrid_search(rw_qs, top_k=100)
    b6a_preds = [
        backend.attribute_price_filter(c, it, dense_scores=dm, strict_unknown_reject=True)[0][:final_k]
        for c, it, dm in zip(b6a_raw, parsed_it, b6a_dms)
    ]

    # 3. Ours (Full Multi-Turn Agentic Search with Three-State UNKNOWN + 3-Level Relax)
    ours_run = run_ours_engine(queries, ["complex_multi_constraint"] * len(queries), cfg, backend, tag_prefix="Stress-Ours")
    ours_preds = ours_run["final_preds"]

    def summarize(preds: List[List[int]]) -> Dict:
        m = eval_metrics(preds, pos_sets)
        m["empty_candidate_rate"] = round(float(np.mean([1.0 if len(p) == 0 else 0.0 for p in preds])), 5)
        m.update(backend.compute_three_state_csr(preds, gt_intents, top_k=10))
        # Breakdown by price_missing_anchor (0 vs 1)
        for flag, name in [(0, "anchor_has_price"), (1, "anchor_price_unknown")]:
            idxs = [i for i, v in enumerate(sdf["price_missing_anchor"]) if int(v) == flag]
            if idxs:
                m[name] = {
                    "n": len(idxs),
                    "Recall@50": round(eval_metrics([preds[i] for i in idxs], [pos_sets[i] for i in idxs])["Recall@50"], 4),
                    "empty_rate": round(float(np.mean([1.0 if len(preds[i]) == 0 else 0.0 for i in idxs])), 4),
                }
        return m

    out = {
        "note": "Independent Hard Multi-Constraint Stress Set (STRICTLY SEPARATED from Native 4K Test Set)",
        "n_queries": len(sdf),
        "elapsed_sec": round(time.time() - t0, 2),
        "B4_Hybrid_RuleFilter": summarize(b4_preds),
        "B6a_Strict_NoUnknown_NoRelax": summarize(b6a_preds),
        "Ours_Agentic_ThreeState_Relax": summarize(ours_preds),
    }
    if args.smoke == 0:
        with open(rep_dir / "phase2_stress_test.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    print(
        f"[Stress-500] B4 R@50={out['B4_Hybrid_RuleFilter']['Recall@50']:.4f} | "
        f"B6a R@50={out['B6a_Strict_NoUnknown_NoRelax']['Recall@50']:.4f} (empty={out['B6a_Strict_NoUnknown_NoRelax']['empty_candidate_rate']:.3f}) | "
        f"Ours R@50={out['Ours_Agentic_ThreeState_Relax']['Recall@50']:.4f} (empty={out['Ours_Agentic_ThreeState_Relax']['empty_candidate_rate']:.3f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
