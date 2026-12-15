#!/usr/bin/env python3
"""Phase 2 Step 2 (Ours): Full Multi-Turn Agentic Search with Three-State Verification & 3-Level Relax-and-Fallback."""
import argparse
import json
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

from llm_batch import batch_generate_dual_gpu
from run_b6_baselines import _format_cand_summary, _merge_candidates, eval_with_slices
from schema import (
    INTENT_SYSTEM_PROMPT,
    TURN_DECISION_SYSTEM_PROMPT,
    parse_intent_schema,
    parse_turn_decision,
)
from tools import CatalogBackend


def run_ours_engine(
    orig_queries: List[str],
    complexities: List[str],
    cfg: Dict,
    backend: CatalogBackend,
    tag_prefix: str = "Ours",
    generate=batch_generate_dual_gpu,
):
    """Run batch-synchronous multi-turn Agentic Search with 4 standard tools."""
    n = len(orig_queries)
    llm_model = cfg["models"]["llm_model"]
    lcfg = cfg["llm"]
    acfg = cfg["agent"]
    final_k = int(cfg["retrieval"]["final_top_k"])
    max_turns = int(acfg["max_turns"])
    min_keep = int(acfg["min_keep"])
    relax_ratio = float(acfg["relax_price_ratio"])
    early_stop_n = int(acfg["early_stop_min_strict"])

    backend.unload_bge_gpu()

    # --- Turn 1: Intent Schema Extraction + Initial Hybrid Search + Three-State Filter ---
    t1_msgs = [
        [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"用户查询：{q}"},
        ]
        for q in orig_queries
    ]
    t1_raw, t1_in, t1_out, llm_sec = generate(
        llm_model,
        t1_msgs,
        batch_size=int(lcfg["batch_size"]),
        max_input_len=int(lcfg["max_input_len"]),
        max_new_tokens=int(lcfg["intent_max_new_tokens"]),
        tag=f"{tag_prefix}-Turn1",
    )
    intents, parse_oks = [], []
    for raw, oq in zip(t1_raw, orig_queries):
        sc, ok = parse_intent_schema(raw, oq)
        intents.append(sc)
        parse_oks.append(ok)

    rw_queries = [
        f"{oq} {it['rewritten_query']}" if it["rewritten_query"] != oq else oq
        for oq, it in zip(orig_queries, intents)
    ]
    cur_raw, cur_dmaps, ret_sec = backend.batch_hybrid_search(rw_queries, top_k=100)

    strict_kept: List[List[int]] = []
    for cands, it, dm in zip(cur_raw, intents, cur_dmaps):
        kept, _ = backend.attribute_price_filter(
            cands, it, dense_scores=dm, strict_unknown_reject=False
        )
        strict_kept.append(kept)

    turns_used = [1] * n
    tot_in = list(t1_in)
    tot_out = list(t1_out)
    lookup_notes = [""] * n

    # Only complex queries or queries with < early_stop_n three-state candidates proceed to Turn 2
    active = [
        i
        for i in range(n)
        if parse_oks[i] == 1
        and (len(strict_kept[i]) < early_stop_n or complexities[i] == "complex_multi_constraint")
    ]

    for turn in range(2, max_turns + 1):
        if not active:
            break
        msgs = []
        for idx in active:
            summ = _format_cand_summary(backend, strict_kept[idx] or cur_raw[idx], limit=5)
            extra = f"\n上轮商品核验详情：\n{lookup_notes[idx]}" if lookup_notes[idx] else ""
            u_txt = (
                f"原始查询：{orig_queries[idx]}\n"
                f"当前Intent Schema：{json.dumps(intents[idx], ensure_ascii=False)}\n"
                f"三态核验通过候选数：{len(strict_kept[idx])}（已保留价格/品牌未知商品）\n"
                f"Top候选摘要：\n{summ}{extra}\n"
                f"当前是第 {turn}/{max_turns} 轮，请输出下一步工具调用 JSON。"
            )
            msgs.append(
                [
                    {"role": "system", "content": TURN_DECISION_SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ]
            )
        raw_act, tin, tout, lsec = generate(
            llm_model,
            msgs,
            batch_size=int(lcfg["batch_size"]),
            max_input_len=int(lcfg["max_input_len"]),
            max_new_tokens=int(lcfg["turn_max_new_tokens"]),
            tag=f"{tag_prefix}-Turn{turn}",
        )
        llm_sec += lsec

        search_idxs, search_qs, next_active = [], [], []
        for idx, rtxt, i_t, o_t in zip(active, raw_act, tin, tout):
            tot_in[idx] += i_t
            tot_out[idx] += o_t
            turns_used[idx] = turn
            act, _ = parse_turn_decision(rtxt)
            action = act["action"]
            if action == "hybrid_search" and act["query_text"]:
                q_next = act["query_text"]
                if act["category_hint"] and act["category_hint"] not in q_next:
                    q_next = f"{q_next} {act['category_hint']}"
                search_idxs.append(idx)
                search_qs.append(q_next)
            elif action == "item_detail_lookup" and turn < max_turns:
                pool = strict_kept[idx] or cur_raw[idx]
                pick_ids = [pool[j] for j in act["lookup_indices"] if 0 <= j < len(pool)][:5]
                if not pick_ids:
                    pick_ids = pool[:3]
                lookup_notes[idx] = _format_cand_summary(backend, pick_ids, limit=5)
                next_active.append(idx)
            # "finish" or "relax_and_fallback" exits multi-turn loop -> handled deterministically below

        if search_idxs:
            new_cands, new_dms, rsec = backend.batch_hybrid_search(search_qs, top_k=100)
            ret_sec += rsec
            for idx, nc, ndm in zip(search_idxs, new_cands, new_dms):
                cur_raw[idx] = _merge_candidates(cur_raw[idx], nc, max_n=160)
                cur_dmaps[idx].update(ndm)
                kept, _ = backend.attribute_price_filter(
                    cur_raw[idx], intents[idx], dense_scores=cur_dmaps[idx], strict_unknown_reject=False
                )
                strict_kept[idx] = kept
                if len(kept) < min_keep and turn < max_turns:
                    next_active.append(idx)
        active = next_active

    # --- Finalize every session via 3-Level relax_and_fallback (guarantee empty_rate ~ 0%) ---
    final_preds: List[List[int]] = []
    relax_levels: List[int] = []
    for idx in range(n):
        if parse_oks[idx] == 0:
            final_preds.append(cur_raw[idx][:final_k])
            relax_levels.append(4)
            continue
        cands_k, rlvl, _ = backend.relax_and_fallback(
            cur_raw[idx],
            intents[idx],
            dense_scores=cur_dmaps[idx],
            min_keep=min_keep,
            target_k=final_k,
            price_relax_ratio=relax_ratio,
        )
        final_preds.append(cands_k)
        relax_levels.append(rlvl)

    return {
        "final_preds": final_preds,
        "intents": intents,
        "parse_oks": parse_oks,
        "turns_used": turns_used,
        "relax_levels": relax_levels,
        "tot_in": tot_in,
        "tot_out": tot_out,
        "llm_sec": llm_sec,
        "ret_sec": ret_sec,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--smoke", type=int, default=0, help="Run only first N sessions for smoke test")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    out_dir = Path(cfg["paths"]["agent_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(proc_dir / "agent_subset_test_sessions.parquet").to_pandas()
    if args.smoke > 0:
        df = df.iloc[: args.smoke].reset_index(drop=True)
    n = len(df)
    orig_queries = df["query"].fillna("").tolist()
    complexities = df["query_complexity"].fillna("simple_short").tolist()
    pos_sets = []
    for ck, pu in zip(df["clicked_item_ids"], df["purchased_item_ids"]):
        s = set()
        if ck is not None:
            s.update(int(x) for x in ck)
        if pu is not None:
            s.update(int(x) for x in pu)
        pos_sets.append(s)

    backend = CatalogBackend(cfg, load_retrievers=True)
    run = run_ours_engine(orig_queries, complexities, cfg, backend, tag_prefix="Ours")

    res = eval_with_slices(run["final_preds"], pos_sets, complexities, run["intents"], backend)
    rlvl_dist = {str(lv): int(sum(1 for x in run["relax_levels"] if x == lv)) for lv in range(5)}
    avg_ms = (run["llm_sec"] + run["ret_sec"]) * 1000.0 / n

    out = {
        "method": "Ours_Agentic_Search",
        "n_total_sessions": n,
        "smoke": args.smoke,
        "elapsed_sec": round(time.time() - t0, 2),
        "parse_ok_rate": round(float(np.mean(run["parse_oks"])), 5),
        "avg_tool_turns": round(float(np.mean(run["turns_used"])), 3),
        "relax_level_dist": rlvl_dist,
        "avg_ms_per_query": round(avg_ms, 2),
        "avg_in_tokens": round(float(np.mean(run["tot_in"])), 2),
        "avg_out_tokens": round(float(np.mean(run["tot_out"])), 2),
        **res,
    }

    if args.smoke == 0:
        with open(rep_dir / "ours_agentic_search.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        # Persist standardized Top-50 candidate pool + Intent Schema JSON for Phase 3
        pd.DataFrame(
            {
                "user_id": df["user_id"],
                "session_id": df["session_id"],
                "query": orig_queries,
                "query_complexity": complexities,
                "candidate_item_ids": run["final_preds"],
                "parse_ok": run["parse_oks"],
                "tool_turns": run["turns_used"],
                "relax_level": run["relax_levels"],
                "in_tokens": run["tot_in"],
                "out_tokens": run["tot_out"],
                "intent_json": [json.dumps(x, ensure_ascii=False) for x in run["intents"]],
            }
        ).to_parquet(out_dir / "agent_test_candidates_4k.parquet", index=False)

    print(
        f"[Ours Agentic Search] R@50={out['agent_subset_test']['Recall@50']:.4f}, "
        f"HR@50={out['agent_subset_test']['HR@50']:.4f}, "
        f"CSR_nv@10={out['agent_subset_test']['CSR_non_violation@10']:.4f}, "
        f"empty={out['agent_subset_test']['empty_candidate_rate']:.4f}, "
        f"avg_turns={out['avg_tool_turns']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
