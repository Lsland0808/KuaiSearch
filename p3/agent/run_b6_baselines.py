#!/usr/bin/env python3
"""Phase 2 Step 1 (B6a Fixed Workflow & B6b Naive ReAct): Baselines on locked 4K Stratified Agent Subset."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))

from eval_bm25 import eval_metrics, load_test_sessions
from llm_batch import batch_generate_dual_gpu
from schema import (
    INTENT_SYSTEM_PROMPT,
    TURN_DECISION_SYSTEM_PROMPT,
    parse_intent_schema,
    parse_turn_decision,
)
from tools import CatalogBackend


def _format_cand_summary(backend: CatalogBackend, cand_ids: List[int], limit: int = 5) -> str:
    details = backend.item_detail_lookup(cand_ids, max_items=limit)
    if not details:
        return "当前候选为空（0条）。"
    lines = []
    for i, d in enumerate(details):
        pr = f"{d['price_yuan']}元" if d["price_yuan"] is not None else "价格未知"
        lines.append(f"[{i}] {d['title']} | 品牌:{d['brand']} | 类目:{d['category']} | {pr}")
    return "\n".join(lines)


def _merge_candidates(existing: List[int], new_ids: List[int], max_n: int = 100) -> List[int]:
    seen = set(existing)
    out = list(existing)
    for iid in new_ids:
        if iid not in seen:
            out.append(iid)
            seen.add(iid)
            if len(out) >= max_n:
                break
    return out


def eval_with_slices(
    pred_ids: List[List[int]],
    pos_sets: List[set],
    complexities: List[str],
    intents: List[Dict],
    backend: CatalogBackend,
) -> Dict:
    # Restrict Recall/HR to sessions with >=1 positive (identical to Phase 1 protocol)
    pos_idx = [i for i, ps in enumerate(pos_sets) if len(ps) > 0]
    sub_m = eval_metrics([pred_ids[i] for i in pos_idx], [pos_sets[i] for i in pos_idx])
    empty_rate = float(np.mean([1.0 if len(p) == 0 else 0.0 for p in pred_ids]))
    sub_m["empty_candidate_rate"] = round(empty_rate, 5)
    sub_m.update(backend.compute_three_state_csr(pred_ids, intents, top_k=10))

    slices = {}
    for comp in ["simple_short", "complex_multi_constraint"]:
        idxs = [i for i in pos_idx if complexities[i] == comp]
        if idxs:
            sm = eval_metrics([pred_ids[i] for i in idxs], [pos_sets[i] for i in idxs])
            c_all = [i for i, c in enumerate(complexities) if c == comp]
            sm["empty_candidate_rate"] = round(float(np.mean([1.0 if len(pred_ids[i]) == 0 else 0.0 for i in c_all])), 5)
            slices[comp] = sm
    return {"agent_subset_test": sub_m, "by_query_complexity": slices}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    parser.add_argument("--smoke", type=int, default=0, help="Run only first N sessions for smoke test")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    llm_model = cfg["models"]["llm_model"]
    lcfg = cfg["llm"]
    final_k = int(cfg["retrieval"]["final_top_k"])

    # Load ALL 4,000 agent_subset_test_sessions (keep both positive and 0-positive for empty_rate/latency)
    import pyarrow.parquet as pq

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
    backend.unload_bge_gpu()

    # =========================================================================
    # Turn 1 (Shared initial intent parse & rewrite by Qwen2.5-7B-Instruct)
    # =========================================================================
    t_b6a = time.time()
    t1_msgs = [
        [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"用户查询：{q}"},
        ]
        for q in orig_queries
    ]
    t1_raw, t1_in, t1_out, t1_llm_sec = batch_generate_dual_gpu(
        llm_model,
        t1_msgs,
        batch_size=int(lcfg["batch_size"]),
        max_input_len=int(lcfg["max_input_len"]),
        max_new_tokens=int(lcfg["intent_max_new_tokens"]),
        tag="B6-Turn1",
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
    raw_cands, dense_maps, ret1_sec = backend.batch_hybrid_search(rw_queries, top_k=100)

    # =========================================================================
    # B6a: Fixed Workflow (1 rewrite + 1 hybrid_search + 1 strict filter, NO UNKNOWN protection, NO relaxation)
    # =========================================================================
    b6a_preds: List[List[int]] = []
    for cands, it, dm in zip(raw_cands, intents, dense_maps):
        kept, _ = backend.attribute_price_filter(
            cands, it, dense_scores=dm, strict_unknown_reject=True
        )
        b6a_preds.append(kept[:final_k])

    b6a_res = eval_with_slices(b6a_preds, pos_sets, complexities, intents, backend)
    b6a_out = {
        "method": "B6a_Fixed_Workflow",
        "n_total_sessions": n,
        "smoke": args.smoke,
        "elapsed_sec": round(time.time() - t_b6a, 2),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        "avg_tool_turns": 1.0,
        "avg_ms_per_query": round((t1_llm_sec + ret1_sec) * 1000.0 / n, 2),
        "avg_in_tokens": round(float(np.mean(t1_in)), 2),
        "avg_out_tokens": round(float(np.mean(t1_out)), 2),
        **b6a_res,
    }
    if args.smoke == 0:
        with open(rep_dir / "b6a_workflow.json", "w", encoding="utf-8") as f:
            json.dump(b6a_out, f, ensure_ascii=False, indent=2)
    print(
        f"[B6a Fixed Workflow] R@50={b6a_out['agent_subset_test']['Recall@50']:.4f}, "
        f"HR@50={b6a_out['agent_subset_test']['HR@50']:.4f}, "
        f"empty={b6a_out['agent_subset_test']['empty_candidate_rate']:.4f}, "
        f"parse_ok={b6a_out['parse_ok_rate']:.4f}",
        flush=True,
    )

    # =========================================================================
    # B6b: Naive ReAct Multi-Turn Agent (up to 3 turns, NO three-state UNKNOWN protection, NO 3-level relaxation)
    # =========================================================================
    t_b6b = time.time()
    max_turns = int(cfg["agent"]["max_turns"])
    cur_cands = [list(x) for x in b6a_preds]
    cur_raw = [list(x) for x in raw_cands]
    cur_dmaps = [dict(x) for x in dense_maps]
    turns_used = [1] * n
    tot_in = list(t1_in)
    tot_out = list(t1_out)
    llm_sec_acc = t1_llm_sec
    ret_sec_acc = ret1_sec

    # Active sessions for Turn 2+: naive ReAct continues if strict filtered < 10 or query is complex
    active = [i for i in range(n) if len(cur_cands[i]) < 10 or complexities[i] == "complex_multi_constraint"]

    for turn in range(2, max_turns + 1):
        if not active:
            break
        msgs = []
        for idx in active:
            summ = _format_cand_summary(backend, cur_cands[idx], limit=5)
            u_txt = (
                f"原始查询：{orig_queries[idx]}\n"
                f"当前解析约束：{json.dumps(intents[idx], ensure_ascii=False)}\n"
                f"当前过滤后候选数：{len(cur_cands[idx])}\n"
                f"Top候选摘要：\n{summ}\n"
                f"当前是第 {turn}/{max_turns} 轮，请决定下一步动作。"
            )
            msgs.append(
                [
                    {"role": "system", "content": TURN_DECISION_SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ]
            )
        raw_act, tin, tout, lsec = batch_generate_dual_gpu(
            llm_model,
            msgs,
            batch_size=int(lcfg["batch_size"]),
            max_input_len=int(lcfg["max_input_len"]),
            max_new_tokens=int(lcfg["turn_max_new_tokens"]),
            tag=f"B6b-Turn{turn}",
        )
        llm_sec_acc += lsec

        search_idxs, search_qs, next_active = [], [], []
        for idx, rtxt, i_t, o_t in zip(active, raw_act, tin, tout):
            tot_in[idx] += i_t
            tot_out[idx] += o_t
            turns_used[idx] = turn
            act, _ = parse_turn_decision(rtxt)
            if act["action"] == "hybrid_search" and act["query_text"]:
                search_idxs.append(idx)
                search_qs.append(act["query_text"])
            elif act["action"] == "item_detail_lookup" and turn < max_turns:
                # Naive ReAct inspects details and stays active for another turn
                next_active.append(idx)

        if search_idxs:
            new_cands, new_dms, rsec = backend.batch_hybrid_search(search_qs, top_k=100)
            ret_sec_acc += rsec
            for idx, nc, ndm in zip(search_idxs, new_cands, new_dms):
                cur_raw[idx] = _merge_candidates(cur_raw[idx], nc, max_n=150)
                cur_dmaps[idx].update(ndm)
                # Naive ReAct still uses strict_unknown_reject=True (no three-state protection or priority relaxation)
                kept, _ = backend.attribute_price_filter(
                    cur_raw[idx], intents[idx], dense_scores=cur_dmaps[idx], strict_unknown_reject=True
                )
                cur_cands[idx] = kept[:final_k]
                if len(cur_cands[idx]) < 5 and turn < max_turns:
                    next_active.append(idx)
        active = next_active

    b6b_res = eval_with_slices(cur_cands, pos_sets, complexities, intents, backend)
    b6b_out = {
        "method": "B6b_Naive_ReAct",
        "n_total_sessions": n,
        "smoke": args.smoke,
        "elapsed_sec": round(time.time() - t_b6b + (t1_llm_sec + ret1_sec), 2),
        "parse_ok_rate": round(float(np.mean(parse_oks)), 5),
        "avg_tool_turns": round(float(np.mean(turns_used)), 3),
        "avg_ms_per_query": round((llm_sec_acc + ret_sec_acc) * 1000.0 / n, 2),
        "avg_in_tokens": round(float(np.mean(tot_in)), 2),
        "avg_out_tokens": round(float(np.mean(tot_out)), 2),
        **b6b_res,
    }
    if args.smoke == 0:
        with open(rep_dir / "b6b_naive_react.json", "w", encoding="utf-8") as f:
            json.dump(b6b_out, f, ensure_ascii=False, indent=2)
    print(
        f"[B6b Naive ReAct] R@50={b6b_out['agent_subset_test']['Recall@50']:.4f}, "
        f"HR@50={b6b_out['agent_subset_test']['HR@50']:.4f}, "
        f"empty={b6b_out['agent_subset_test']['empty_candidate_rate']:.4f}, "
        f"avg_turns={b6b_out['avg_tool_turns']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
