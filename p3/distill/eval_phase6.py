#!/usr/bin/env python3
"""Stage 5: Strict same-protocol recall, constraint, Stress-500, and frozen 5-seed D6/D7 ranking evaluation."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from compact_schema import get_system_prompt, parse_by_mode
from intent_cache import TrainOnlyIntentCache
from paired_metrics import bootstrap, evaluate
from router_pipeline import assign_three_way_routes, fit_train_only_router, score_test_sessions
from schema import parse_intent_schema

SEEDS = [42, 1234, 2026, 3407, 5678]


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(f"[eval_phase6] ASSERTION FAILED: {msg}")


def compute_session_recall_csr(
    preds: List[List[int]],
    pos_sets: List[set],
    intents: List[Dict],
    backend,
) -> Tuple[pd.DataFrame, Dict]:
    """Compute per-session Recall@50, HR@50, empty_rate, CSR_strict@10, CSR_non_viol@10."""
    rows = []
    for cands, pos, it in zip(preds, pos_sets, intents):
        n_c = len(cands)
        is_empty = int(n_c == 0)
        has_pos = int(len(pos) > 0)
        if has_pos:
            hit_n = sum(1 for x in cands[:50] if int(x) in pos)
            r50 = hit_n / len(pos)
            hr50 = 1.0 if hit_n > 0 else 0.0
        else:
            r50 = np.nan
            hr50 = np.nan

        has_hard = bool(it.get("has_explicit_budget") or it.get("must_brands") or it.get("must_attrs"))
        if has_hard:
            top10 = cands[:10]
            strict_ok, nv_ok = 0, 0
            for iid in top10:
                status = backend.verify_item_three_state(int(iid), it)
                if status == "PASS":
                    strict_ok += 1
                    nv_ok += 1
                elif status == "UNKNOWN":
                    nv_ok += 1
            csr_strict = strict_ok / 10.0
            csr_nv = nv_ok / 10.0
        else:
            csr_strict = np.nan
            csr_nv = np.nan
        rows.append(
            {
                "has_pos": has_pos,
                "Recall50": r50,
                "HR50": hr50,
                "empty": is_empty,
                "has_hard": int(has_hard),
                "CSR_strict10": csr_strict,
                "CSR_non_viol10": csr_nv,
            }
        )
    df = pd.DataFrame(rows)
    summary = {
        "n_total": len(df),
        "n_pos": int(df["has_pos"].sum()),
        "Recall@50": round(float(df["Recall50"].dropna().mean()), 5) if df["has_pos"].any() else 0.0,
        "HR@50": round(float(df["HR50"].dropna().mean()), 5) if df["has_pos"].any() else 0.0,
        "empty_candidate_rate": round(float(df["empty"].mean()), 5),
        "n_hard_constraint": int(df["has_hard"].sum()),
        "CSR_strict@10": round(float(df["CSR_strict10"].dropna().mean()), 5) if df["has_hard"].any() else 0.0,
        "CSR_non_viol@10": round(float(df["CSR_non_viol10"].dropna().mean()), 5) if df["has_hard"].any() else 0.0,
    }
    return df, summary


def paired_session_bootstrap(
    student_vals: np.ndarray,
    teacher_vals: np.ndarray,
    reps: int = 10000,
    seed: int = 42,
) -> Dict:
    valid = np.isfinite(student_vals) & np.isfinite(teacher_vals)
    d = student_vals[valid] - teacher_vals[valid]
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


def _safe_verify_item(backend, iid: int, intent: Dict) -> str:
    """Wrapper matching CatalogBackend.attribute_price_filter three-state semantics."""
    if hasattr(backend, "verify_item_three_state"):
        return backend.verify_item_three_state(iid, intent)
    r = backend.id_to_row.get(iid)
    if r is None:
        return "UNKNOWN"
    bmin = intent.get("budget_min")
    bmax = intent.get("budget_max")
    if bmin is not None or bmax is not None:
        p_miss = int(backend.price_missing[r])
        price = float(backend.prices[r]) if p_miss == 0 else np.nan
        if p_miss == 1 or np.isnan(price):
            return "UNKNOWN"
        if bmin is not None and price < float(bmin):
            return "FAIL"
        if bmax is not None and price > float(bmax):
            return "FAIL"
    brands = [str(b).lower() for b in (intent.get("must_brands") or []) if b]
    if brands:
        ib = str(backend.brands[r] or "").lower()
        it = str(backend.titles[r] or "").lower()
        if not ib or ib in ("unknown", "无品牌", "none"):
            if not any(b in it for b in brands):
                return "UNKNOWN"
        elif not any(b in ib or b in it for b in brands):
            return "FAIL"
    return "PASS"


class _BackendAdapter:
    def __init__(self, backend):
        self.b = backend

    def verify_item_three_state(self, iid: int, intent: Dict) -> str:
        return _safe_verify_item(self.b, iid, intent)


def run_retrieval_with_intents(
    orig_queries: List[str],
    intents: List[Dict],
    backend,
    final_k: int = 50,
    min_keep: int = 10,
    relax_ratio: float = 0.2,
) -> Tuple[List[List[int]], List[int], float]:
    rw_qs = [
        f"{oq} {it['rewritten_query']}" if it.get("rewritten_query") and it["rewritten_query"] != oq else oq
        for oq, it in zip(orig_queries, intents)
    ]
    cur_raw, cur_dmaps, ret_sec = backend.batch_hybrid_search(rw_qs, top_k=100)
    preds, rlvls = [], []
    for cands, it, dm in zip(cur_raw, intents, cur_dmaps):
        ck, lv, _ = backend.relax_and_fallback(
            cands, it, dense_scores=dm, min_keep=min_keep, target_k=final_k, price_relax_ratio=relax_ratio
        )
        preds.append(ck)
        rlvls.append(lv)
    return preds, rlvls, ret_sec


def eval_frozen_d6_d7_on_intents(
    tag: str,
    intent_parquet: Path,
    p34_run_dir: Path,
    out_dir: Path,
    smoke: bool = False,
) -> Dict:
    """Extract item evidence from student intents and score with frozen 5-seed D6/D7 from runs/phase3_4/full-v1/."""
    from extract_intent_features import extract_split
    from scale_data import AGENT_DENSE_COLS, AGENT_SPARSE_COLS, DN, SP, Y, frame
    from scale_train import Trainer
    from tools import CatalogBackend
    from unified_rerank import D, E, F, K, S, audit, load_split, pools

    phase2_cfg = yaml.safe_load((ROOT / "p3/configs/phase2.yaml").read_text(encoding="utf-8"))
    ev_dir = out_dir / "evidence" / tag
    ev_dir.mkdir(parents=True, exist_ok=True)
    ev_path = ev_dir / f"agent_item_evidence_{tag}.parquet"

    if not ev_path.exists():
        backend = CatalogBackend(phase2_cfg, load_retrievers=False)
        extract_split(
            tag,
            D / "agent_subset_test_rank.parquet",
            phase2_cfg,
            backend,
            ev_dir,
            reuse_test_candidates=intent_parquet,
        )
        del backend

    # Load test feature frame using student evidence
    test_f = frame(D / "agent_subset_test_rank.parquet", ev_path)

    # Rebuild train vocab/norm strictly from Phase 3-4 full-v1 train shards (rows-0..4)
    # Match exact scale_data.encode() logic
    shard_frames = []
    for i in range(10):
        sp_path = p34_run_dir / f"shard{i}.parquet"
        if not sp_path.exists():
            break
        shard_frames.append(pd.read_parquet(sp_path))
    _check(len(shard_frames) > 0, f"missing shard*.parquet in {p34_run_dir}")
    all_tr_va = pd.concat(shard_frames, ignore_index=True)
    recon = json.loads((p34_run_dir / "dataset_reconstruction.json").read_text(encoding="utf-8"))
    n_tr = int(recon["scales"][-1][1])
    tr_f = all_tr_va.iloc[:n_tr]
    va_f = all_tr_va.iloc[n_tr:]

    sizes = {}
    sparse = [np.empty((len(f), len(SP)), np.int32) for f in (tr_f.iloc[:1], va_f.iloc[:1], test_f)]
    for j, c in enumerate(SP):
        freq = 1 if c in AGENT_SPARSE_COLS + ["search_entrance", "gender", "age_bucket"] else 2
        count = tr_f[c].value_counts()
        vocab = count[count >= freq].index.sort_values()
        sizes[c] = len(vocab) + 1
        for f, x in zip((tr_f.iloc[:1], va_f.iloc[:1], test_f), sparse):
            x[:, j] = vocab.get_indexer(f[c]) + 1

    mu = tr_f[DN].mean().astype(float)
    sd = tr_f[DN].astype(float).std(ddof=0)
    sd[sd < 1e-6] = 1.0
    mu["price_missing_mask"] = 0.0
    sd["price_missing_mask"] = 1.0
    dense = [((f[DN] - mu) / sd).to_numpy(np.float32) for f in (tr_f.iloc[:1], va_f.iloc[:1], test_f)]

    # Load 4 locked evaluation pools and assert exact counts
    r = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    (out_dir / "pool_audit").mkdir(parents=True, exist_ok=True)
    joined = pools(r, out_dir / "pool_audit")
    in_b4 = joined["b"].notna().to_numpy(bool)
    in_ours = joined["o"].notna().to_numpy(bool)
    in_union = in_b4 | in_ours
    _check(len(joined) == 118532, f"exposure rows={len(joined)} != 118532")
    _check(int(in_union.sum()) == 9960, f"union rows={int(in_union.sum())} != 9960")

    # Infer with frozen 5-seed D7 (Student -> D7) and load cached D6 (Base) preds
    d7_preds = []
    d6_preds = []
    for seed in SEEDS:
        d7_dir = p34_run_dir / f"D7-{seed}"
        d6_dir = p34_run_dir / f"D6-{seed}"
        best7 = json.loads((d7_dir / "validation.json").read_text(encoding="utf-8"))
        tr_obj = Trainer(([tr_f.iloc[:1], va_f.iloc[:1], test_f], sizes, sparse, dense), variant=1, seed=seed)
        tr_obj.model.load_state_dict(
            torch.load(d7_dir / f"best{best7['epoch']}.pt", map_location="cpu", weights_only=True)
        )
        p7, _ = tr_obj.predict(2)
        d7_preds.append(p7[:, 0])
        d6_preds.append(np.load(d6_dir / "pred.npy")[:, 0])
        del tr_obj
        torch.cuda.empty_cache()

    p_d7_teacher = [np.load(p34_run_dir / f"D7-{s}" / "pred.npy")[:, 0] for s in SEEDS]
    p_student_avg = np.mean(d7_preds, axis=0)
    p_teacher_avg = np.mean(p_d7_teacher, axis=0)
    p_d6_avg = np.mean(d6_preds, axis=0)

    pool_masks = {
        "union": in_union,
        "exposure": np.ones(len(joined), dtype=bool),
        "B4": in_b4,
        "Ours": in_ours,
    }

    res_pools = {}
    reps = 100 if smoke else 10000
    for pname, mask in pool_masks.items():
        sub = joined[mask]
        i_stu, s_stu = evaluate(sub, p_student_avg[mask])
        i_tch, s_tch = evaluate(sub, p_teacher_avg[mask])
        i_d6, s_d6 = evaluate(sub, p_d6_avg[mask])
        if pname == "union":
            _check(i_stu["rows"] == 9960 and i_stu["mixed"] == 588, f"union assert failed: {i_stu}")
        if pname == "exposure":
            _check(i_stu["rows"] == 118532 and i_stu["mixed"] == 2043, f"exposure assert failed: {i_stu}")
        boot = bootstrap(
            {"student_minus_teacher": (s_stu, s_tch), "student_minus_d6": (s_stu, s_d6)},
            reps=reps,
        )
        res_pools[pname] = {
            "student_d7": i_stu,
            "teacher_d7": i_tch,
            "d6_base": i_d6,
            "bootstrap": boot,
        }

    np.save(ev_dir / f"pred_d7_{tag}.npy", p_student_avg)
    return res_pools


def run_eval_stage(args):
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    phase2_cfg = yaml.safe_load((ROOT / "p3/configs/phase2.yaml").read_text(encoding="utf-8"))

    # Part 5A: Recall & CSR (skip if --only-ranking)
    intent_dir = out_dir / "test_intents"
    intent_dir.mkdir(parents=True, exist_ok=True)
    if not args.only_ranking:
        # Load test sessions
        ts_df = pd.read_parquet(ROOT / "data/processed/agent_subset_test_sessions.parquet")
        if args.smoke > 0:
            ts_df = ts_df.iloc[: args.smoke].reset_index(drop=True)
        orig_queries = ts_df["query"].fillna("").tolist()
        sids = ts_df["session_id"].astype(int).tolist()
        pos_sets = []
        for ck, pu in zip(ts_df["clicked_item_ids"], ts_df["purchased_item_ids"]):
            s = set()
            if ck is not None:
                s.update(int(x) for x in ck)
            if pu is not None:
                s.update(int(x) for x in pu)
            pos_sets.append(s)

        # Load 7B Teacher reference from Phase 2 locked artifact
        teacher_cand_pq = ROOT / "data/processed/agent_outputs/agent_test_candidates_4k.parquet"
        tdf = pd.read_parquet(teacher_cand_pq).set_index("session_id")
        t_intents, t_preds, t_parse = [], [], []
        for sid, oq in zip(sids, orig_queries):
            row = tdf.loc[sid]
            t_intents.append(json.loads(row["intent_json"]))
            t_preds.append([int(x) for x in row["candidate_item_ids"]])
            t_parse.append(int(row["parse_ok"]))

        from tools import CatalogBackend
        backend = CatalogBackend(phase2_cfg, load_retrievers=True)
        adapter = _BackendAdapter(backend)

        t_sess_df, t_summary = compute_session_recall_csr(t_preds, pos_sets, t_intents, adapter)
        t_summary["parse_ok_rate"] = round(float(np.mean(t_parse)), 5)
        all_recall = {"7B_Teacher_HF": t_summary}

        # Evaluate each student model intent parquet (generated by vLLM stage)
        reps = 100 if args.smoke > 0 else 10000

        for spec in args.students:
            tag, model_path, schema_mode = spec.split(":")
            ipq = intent_dir / f"intents_{tag}.parquet"
            if not ipq.exists():
                print(f"[Stage 5] Missing pre-generated intents {ipq}, skipping {tag}", flush=True)
                continue
            sdf = pd.read_parquet(ipq).set_index("session_id")
            s_intents, s_parse, s_turns, s_rlvls = [], [], [], []
            for sid, oq in zip(sids, orig_queries):
                row = sdf.loc[sid]
                s_intents.append(json.loads(row["intent_json"]))
                s_parse.append(int(row["parse_ok"]))
                s_turns.append(int(row.get("tool_turns", 1)))
                s_rlvls.append(int(row.get("relax_level", 0)))

            s_preds, s_rlvls, ret_sec = run_retrieval_with_intents(orig_queries, s_intents, backend)
            s_sess_df, s_summary = compute_session_recall_csr(s_preds, pos_sets, s_intents, adapter)
            s_summary["parse_ok_rate"] = round(float(np.mean(s_parse)), 5)
            s_summary["bootstrap_vs_7B"] = {
                "Recall@50": paired_session_bootstrap(
                    s_sess_df["Recall50"].to_numpy(), t_sess_df["Recall50"].to_numpy(), reps=reps
                ),
                "HR@50": paired_session_bootstrap(
                    s_sess_df["HR50"].to_numpy(), t_sess_df["HR50"].to_numpy(), reps=reps
                ),
                "CSR_non_viol@10": paired_session_bootstrap(
                    s_sess_df["CSR_non_viol10"].to_numpy(), t_sess_df["CSR_non_viol10"].to_numpy(), reps=reps
                ),
            }
            all_recall[tag] = s_summary
            print(
                f"[Stage 5a {tag}] R@50={s_summary['Recall@50']:.4f} (d={s_summary['bootstrap_vs_7B']['Recall@50']['delta']:+.4f}), "
                f"HR@50={s_summary['HR@50']:.4f}, CSR_nv@10={s_summary['CSR_non_viol@10']:.4f}, "
                f"empty={s_summary['empty_candidate_rate']:.4f}, parse_ok={s_summary['parse_ok_rate']:.4f}",
                flush=True,
            )

        del backend
        (rep_dir / "stage5a_recall_csr.json").write_text(
            json.dumps(all_recall, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Also evaluate +Cache and +Router (tau=0.8) on the first student model (or compact 3B/1.5B)
        cache_path = out_dir / "cache/train_intent_cache.json"
        if cache_path.exists() and args.students:
            from tools import CatalogBackend
            backend = CatalogBackend(phase2_cfg, load_retrievers=True)
            adapter = _BackendAdapter(backend)
            cache = TrainOnlyIntentCache.load(cache_path)
            scaler, clf = fit_train_only_router(ROOT / "data/processed/agent_subset_train.parquet")
            ts_scored, _ = score_test_sessions(
                scaler, clf,
                ROOT / "data/processed/agent_subset_test_rank.parquet",
                ROOT / "data/processed/agent_subset_test_sessions.parquet",
            )
            if args.smoke > 0:
                ts_scored = ts_scored[ts_scored["session_id"].isin(sids)].reset_index(drop=True)
            p_map = dict(zip(ts_scored["session_id"].astype(int), ts_scored["p_complex"].astype(float)))
            for spec in args.students:
                tag = spec.split(":")[0]
                ipq = intent_dir / f"intents_{tag}.parquet"
                if not ipq.exists():
                    continue
                sdf = pd.read_parquet(ipq).set_index("session_id")
                c_intents, c_parse = [], []
                for sid, oq in zip(sids, orig_queries):
                    hit = cache.lookup(oq)
                    if hit is not None:
                        c_intents.append(hit)
                        c_parse.append(1)
                    else:
                        row = sdf.loc[sid]
                        c_intents.append(json.loads(row["intent_json"]))
                        c_parse.append(int(row["parse_ok"]))
                c_preds, _, _ = run_retrieval_with_intents(orig_queries, c_intents, backend)
                c_sess_df, c_summary = compute_session_recall_csr(c_preds, pos_sets, c_intents, adapter)
                c_summary["parse_ok_rate"] = round(float(np.mean(c_parse)), 5)
                c_summary["bootstrap_vs_7B"] = {
                    "Recall@50": paired_session_bootstrap(
                        c_sess_df["Recall50"].to_numpy(), t_sess_df["Recall50"].to_numpy(), reps=reps
                    ),
                    "CSR_non_viol@10": paired_session_bootstrap(
                        c_sess_df["CSR_non_viol10"].to_numpy(), t_sess_df["CSR_non_viol10"].to_numpy(), reps=reps
                    ),
                }
                all_recall[f"{tag}+Cache"] = c_summary

                # Save +Cache intents parquet for Stage 5b D7 scoring
                c_ipq = intent_dir / f"intents_{tag}_cache.parquet"
                pd.DataFrame(
                    {
                        "session_id": sids,
                        "user_id": ts_df["user_id"].astype(int).tolist(),
                        "query": orig_queries,
                        "query_complexity": ts_df["query_complexity"].fillna("simple_short").tolist(),
                        "parse_ok": c_parse,
                        "tool_turns": [1] * len(sids),
                        "relax_level": [0] * len(sids),
                        "intent_json": [json.dumps(x, ensure_ascii=False) for x in c_intents],
                    }
                ).to_parquet(c_ipq, index=False)

                # +Router (tau=0.8): fast sessions use plain query B4 retrieval (no intent constraint),
                # complex sessions use cache+student intent
                r_intents, r_parse = [], []
                for sid, oq, ci, cp in zip(sids, orig_queries, c_intents, c_parse):
                    if p_map.get(sid, 0.0) < 0.8:
                        r_intents.append({"rewritten_query": oq, "has_explicit_budget": 0, "must_brands": [], "must_attrs": [], "target_category": ""})
                        r_parse.append(1)
                    else:
                        r_intents.append(ci)
                        r_parse.append(cp)
                r_preds, _, _ = run_retrieval_with_intents(orig_queries, r_intents, backend)
                r_sess_df, r_summary = compute_session_recall_csr(r_preds, pos_sets, r_intents, adapter)
                r_summary["parse_ok_rate"] = round(float(np.mean(r_parse)), 5)
                r_summary["bootstrap_vs_7B"] = {
                    "Recall@50": paired_session_bootstrap(
                        r_sess_df["Recall50"].to_numpy(), t_sess_df["Recall50"].to_numpy(), reps=reps
                    ),
                    "CSR_non_viol@10": paired_session_bootstrap(
                        r_sess_df["CSR_non_viol10"].to_numpy(), t_sess_df["CSR_non_viol10"].to_numpy(), reps=reps
                    ),
                }
                all_recall[f"{tag}+Cache+Router0.8"] = r_summary
            del backend
            (rep_dir / "stage5a_recall_csr.json").write_text(
                json.dumps(all_recall, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # Part 5B: Downstream frozen 5-seed D6/D7 ranking evaluation (full mode only)
    if args.smoke == 0 and not args.skip_ranking:
        ranking_res = {}
        p34_dir = ROOT / "runs/phase3_4/full-v1"
        for spec in args.students:
            tag = spec.split(":")[0]
            ipq = intent_dir / f"intents_{tag}.parquet"
            if not ipq.exists():
                continue
            print(f"[Stage 5b] Scoring frozen 5-seed D6/D7 with intents from {tag}...", flush=True)
            ranking_res[tag] = eval_frozen_d6_d7_on_intents(
                tag, ipq, p34_dir, out_dir, smoke=False
            )
            c_ipq = intent_dir / f"intents_{tag}_cache.parquet"
            if c_ipq.exists():
                print(f"[Stage 5b] Scoring frozen 5-seed D6/D7 with intents from {tag}+Cache...", flush=True)
                ranking_res[f"{tag}+Cache"] = eval_frozen_d6_d7_on_intents(
                    f"{tag}_cache", c_ipq, p34_dir, out_dir, smoke=False
                )
            u = ranking_res[tag]["union"]
            print(
                f"  [{tag} union n={u['student_d7']['mixed']}] "
                f"Student->D7={u['student_d7']['GAUC']:.4f}, Teacher->D7={u['teacher_d7']['GAUC']:.4f}, "
                f"D6={u['d6_base']['GAUC']:.4f}",
                flush=True,
            )
        (rep_dir / "stage5b_ranking_d6_d7.json").write_text(
            json.dumps(ranking_res, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--students", nargs="+", required=True, help="tag:model_path:schema_mode")
    parser.add_argument("--out-dir", default="runs/phase6_distill")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--skip-ranking", action="store_true")
    parser.add_argument("--only-ranking", action="store_true")
    args = parser.parse_args()
    run_eval_stage(args)


if __name__ == "__main__":
    main()
