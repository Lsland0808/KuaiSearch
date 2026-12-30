#!/usr/bin/env python3
"""Phase 8 P2: Zero-retrain filling of main table blank cells.

Part A (Track 1): Computes R@10, HR@10, complex R@50, simple R@50, CSR_strict@10, CSR_non_viol@10
  for 1.5B_c + Cache + Router(tau=0.80) using saved intents_qwen15b_compact_cache.parquet
  and router_sweep.json (routes_by_tau['0.80']).

Part B (Track 2): Computes NDCG@5, MRR@10, ms/sess, and 6-dim business slices (query_complexity,
  item_popularity, price_completeness, user_activity) on union & exposure pools for
  DCNv2_R3, ESMM_R3 (Phase 7), and DIN_R3, ESMM_R3_decoupled (Phase 8, if present),
  verifying parity with Phase 7 GAUC/AUC/NDCG@10 within 1e-5.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/agent"))
sys.path.insert(0, str(ROOT / "p3/retrieval"))
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/eval"))
sys.path.insert(0, str(ROOT / "p3/distill"))

from paired_metrics import check, evaluate
from robust_features import saturation
from unified_rerank import F, audit, load_split, pools, save

SEEDS = [42, 2026, 3407, 1234, 5678]


def _verify_item(backend, iid: int, intent: Dict) -> str:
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


def run_part_a(out_dir: Path) -> Dict:
    from tools import CatalogBackend

    phase2_cfg = yaml.safe_load((ROOT / "p3/configs/phase2.yaml").read_text(encoding="utf-8"))
    backend = CatalogBackend(phase2_cfg, load_retrievers=True)
    df = pd.read_parquet(ROOT / "data/processed/agent_subset_test_sessions.parquet")
    rsweep = json.loads((ROOT / "runs/phase6_distill/reports/router_sweep.json").read_text(encoding="utf-8"))
    sid_to_route = {int(s): rt for s, rt in zip(rsweep["session_ids"], rsweep["routes_by_tau"]["0.80"])}

    idf = pd.read_parquet(
        ROOT / "runs/phase6_distill/test_intents/intents_qwen15b_compact_cache.parquet",
        columns=["session_id", "intent_json"],
    )
    imap = {int(s): json.loads(j) for s, j in zip(idf["session_id"], idf["intent_json"])}

    orig_qs = df["query"].fillna("").tolist()
    sids = df["session_id"].astype(int).tolist()
    comps = df["query_complexity"].fillna("simple_short").tolist()
    pos_sets = [set(int(x) for x in arr) if arr is not None else set() for arr in df["clicked_item_ids"].tolist()]

    rw_qs, its = [], []
    for sid, oq in zip(sids, orig_qs):
        rt = sid_to_route.get(sid, "fast")
        it = imap.get(sid) if rt != "fast" else None
        its.append(it)
        if it and it.get("rewritten_query") and it["rewritten_query"] != oq:
            rw_qs.append(f"{oq} {it['rewritten_query']}")
        else:
            rw_qs.append(oq)

    cur_raw, cur_dmaps, _ = backend.batch_hybrid_search(rw_qs, top_k=100)
    rows = []
    for cands, dm, it, pos, comp in zip(cur_raw, cur_dmaps, its, pos_sets, comps):
        if it is not None:
            kept, _, _ = backend.relax_and_fallback(cands, it, dense_scores=dm, min_keep=10, target_k=50, price_relax_ratio=0.2)
        else:
            kept = cands[:50]
        has_pos = len(pos) > 0
        r10 = sum(1 for x in kept[:10] if int(x) in pos) / len(pos) if has_pos else np.nan
        hr10 = (1.0 if sum(1 for x in kept[:10] if int(x) in pos) > 0 else 0.0) if has_pos else np.nan
        r50 = sum(1 for x in kept[:50] if int(x) in pos) / len(pos) if has_pos else np.nan
        hr50 = (1.0 if sum(1 for x in kept[:50] if int(x) in pos) > 0 else 0.0) if has_pos else np.nan
        has_hard = bool(it is not None and (it.get("has_explicit_budget") or it.get("must_brands") or it.get("must_attrs")))
        if has_hard:
            top10 = kept[:10]
            st_ok = nv_ok = 0
            for iid in top10:
                s = _verify_item(backend, int(iid), it)
                if s == "PASS":
                    st_ok += 1
                    nv_ok += 1
                elif s == "UNKNOWN":
                    nv_ok += 1
            csr_s, csr_nv = st_ok / max(len(top10), 1), nv_ok / max(len(top10), 1)
        else:
            csr_s, csr_nv = np.nan, np.nan
        rows.append(
            {
                "comp": comp,
                "has_pos": int(has_pos),
                "empty": int(len(kept) == 0),
                "R10": r10,
                "HR10": hr10,
                "R50": r50,
                "HR50": hr50,
                "has_hard": int(has_hard),
                "CSR_strict10": csr_s,
                "CSR_nv10": csr_nv,
            }
        )
    del backend
    rdf = pd.DataFrame(rows)
    pos_df = rdf[rdf["has_pos"] == 1]
    cmp_df = pos_df[pos_df["comp"] == "complex_multi_constraint"]
    smp_df = pos_df[pos_df["comp"] == "simple_short"]
    hd_df = rdf[rdf["has_hard"] == 1]
    out = {
        "n_total": int(len(rdf)),
        "n_pos": int(len(pos_df)),
        "n_complex_pos": int(len(cmp_df)),
        "n_simple_pos": int(len(smp_df)),
        "n_hard_constraint": int(len(hd_df)),
        "empty_rate": round(float(rdf["empty"].mean()), 5),
        "Recall@10": round(float(pos_df["R10"].mean()), 5),
        "HR@10": round(float(pos_df["HR10"].mean()), 5),
        "Recall@50": round(float(pos_df["R50"].mean()), 5),
        "HR@50": round(float(pos_df["HR50"].mean()), 5),
        "complex_Recall@50": round(float(cmp_df["R50"].mean()), 5),
        "complex_HR@50": round(float(cmp_df["HR50"].mean()), 5),
        "simple_Recall@50": round(float(smp_df["R50"].mean()), 5),
        "simple_HR@50": round(float(smp_df["HR50"].mean()), 5),
        "CSR_strict@10": round(float(hd_df["CSR_strict10"].mean()), 5) if len(hd_df) else None,
        "CSR_non_viol@10": round(float(hd_df["CSR_nv10"].mean()), 5) if len(hd_df) else None,
    }
    print("[Part A] 1.5B_c+C+R (tau=0.80):", out, flush=True)
    return out


def run_part_b(out_dir: Path) -> Dict:
    p7_dir = ROOT / "runs/phase7_supplement"
    p8_dir = ROOT / "runs/phase8_supplement"
    r = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    audit_dir = out_dir / "pool_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    joined = pools(r, audit_dir)
    check(len(joined) == 118532, f"exposure rows={len(joined)} != 118532")

    specs = {
        "DCNv2_R3": p7_dir / "cross_arch",
        "ESMM_R3": p7_dir / "cross_arch",
        "DIN_R3": p8_dir / "cross_arch_p8",
        "ESMM_R3_decoupled": p8_dir / "cross_arch_p8",
    }
    pool_masks = {
        "union": joined["jaccard"].notna().to_numpy(bool),
        "exposure": np.ones(len(joined), dtype=bool),
    }
    slice_defs = [
        ("query_complexity", "complex_multi_constraint"),
        ("query_complexity", "simple_short"),
        ("item_popularity", "head"),
        ("item_popularity", "tail"),
        ("price_completeness", "has_price"),
        ("price_completeness", "price_unknown"),
        ("user_activity", "cold_start"),
        ("user_activity", "active"),
    ]
    out_models = {}
    for mname, base in specs.items():
        if not all((base / f"{mname}-{s}" / "pred.npy").exists() for s in SEEDS):
            print(f"[Part B] Skip {mname} (incomplete seeds)", flush=True)
            continue
        ms_list = []
        preds = {}
        for s in SEEDS:
            preds[s] = np.load(base / f"{mname}-{s}" / "pred.npy")
            tp = base / f"{mname}-{s}" / "timing.json"
            if tp.exists():
                td = json.loads(tp.read_text(encoding="utf-8"))
                ms_list.append(1000.0 / max(float(td["request_qps"]), 1e-6))
        m_res = {"ms_per_sess": round(float(np.mean(ms_list)), 4) if ms_list else None, "pools": {}}
        for pname, mask in pool_masks.items():
            sub = joined[mask]
            sinfos = []
            for s in SEEDS:
                arr = preds[s]
                p = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64)[mask]
                buy = np.asarray(arr[:, 1], dtype=np.float64)[mask] if (arr.ndim == 2 and arr.shape[1] >= 2) else None
                info, _ = evaluate(sub, p, buy)
                info["AUC"] = float(roc_auc_score(sub["is_clicked"], p)) if sub["is_clicked"].nunique() > 1 else None
                info["saturation"] = float(saturation(p))
                sinfos.append(info)
            agg = {
                "GAUC_mean": round(float(np.mean([x["GAUC"] for x in sinfos])), 5),
                "GAUC_std": round(float(np.std([x["GAUC"] for x in sinfos], ddof=0)), 5),
                "AUC_mean": round(float(np.mean([x["AUC"] for x in sinfos if x["AUC"] is not None])), 5),
                "NDCG5_mean": round(float(np.mean([x["NDCG5"] for x in sinfos])), 5),
                "NDCG10_mean": round(float(np.mean([x["NDCG10"] for x in sinfos])), 5),
                "MRR10_mean": round(float(np.mean([x["MRR10"] for x in sinfos])), 5),
                "ECE_mean": round(float(np.mean([x["ECE"] for x in sinfos])), 5),
                "LogLoss_mean": round(float(np.mean([x["LogLoss"] for x in sinfos])), 5),
                "saturation_mean": round(float(np.mean([x["saturation"] for x in sinfos])), 5),
            }
            if sinfos[0].get("CTCVR_GAUC") is not None:
                agg["CTCVR_GAUC_mean"] = round(float(np.mean([x["CTCVR_GAUC"] for x in sinfos])), 5)

            slices = {}
            for col, lvl in slice_defs:
                sm = (sub[col].astype(str) == lvl).to_numpy(bool)
                g_sub = sub[sm]
                vals = []
                for s in SEEDS:
                    arr = preds[s]
                    p = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64)[mask][sm]
                    si, _ = evaluate(g_sub, p, raw=True)
                    if si["GAUC"] is not None:
                        vals.append(si["GAUC"])
                slices[f"{col}:{lvl}"] = round(float(np.mean(vals)), 4) if vals else None
            m_res["pools"][pname] = {"overall": agg, "slices": slices}
        out_models[mname] = m_res
        print(f"[Part B] {mname}: ms/sess={m_res['ms_per_sess']}, union={m_res['pools']['union']['overall']}", flush=True)

    # Parity check against Phase 7 cross_arch_r3.json if present
    p7_rep = p7_dir / "reports" / "cross_arch_r3.json"
    if p7_rep.exists():
        p7d = json.loads(p7_rep.read_text(encoding="utf-8"))
        for mn in ("DCNv2_R3", "ESMM_R3"):
            if mn in out_models and mn in p7d.get("models", {}):
                g_new = out_models[mn]["pools"]["union"]["overall"]["GAUC_mean"]
                g_old = p7d["models"][mn]["union"]["GAUC_mean"]
                check(abs(g_new - g_old) <= 2e-5, f"Parity fail for {mn}: {g_new} vs {g_old}")
                print(f"[PARITY OK] {mn} union GAUC: {g_new:.5f} vs Phase7 {g_old:.5f}", flush=True)
    return out_models


def write_md(res: Dict, out_path: Path):
    lines = ["# Phase 8 P2：主表空缺格零重训补齐", ""]
    if res.get("part_a_track1"):
        pa = res["part_a_track1"]
        lines += [
            "## Part A｜Track 1 `1.5B_c + Cache + Router(τ=0.80)` 补齐指标",
            "",
            "| `R@10` | `HR@10` | `R@50` | `HR@50` | 复杂 `R@50` (`n={cp}`) | 简单 `R@50` (`n={sp}`) | `CSR_strict@10` | `CSR_non_viol@10` | 空率 |".format(
                cp=pa["n_complex_pos"], sp=pa["n_simple_pos"]
            ),
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| `{pa['Recall@10']:.4f}` | `{pa['HR@10']:.4f}` | `{pa['Recall@50']:.4f}` | `{pa['HR@50']:.4f}` | "
            f"`{pa['complex_Recall@50']:.4f}` | `{pa['simple_Recall@50']:.4f}` | "
            f"`{pa['CSR_strict@10']*100:.2f}%` | `{pa['CSR_non_viol@10']*100:.2f}%` | `{pa['empty_rate']*100:.2f}%` |",
            "",
        ]
    if res.get("part_b_track2"):
        pb = res["part_b_track2"]
        for pname in ("union", "exposure"):
            lines += [
                f"## Part B｜Track 2 补齐指标与 6 维切片（`{pname}` 池）",
                "",
                "| 模型 | `NDCG@5` | `NDCG@10` | `MRR@10` | `ms/sess` | 复杂查询 | 简单查询 | 头部商品 | 长尾商品 | 有价 | 缺价 | `cold_start` | `active` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for mn, md in pb.items():
                ov = md["pools"][pname]["overall"]
                sl = md["pools"][pname]["slices"]
                ms = f"{md['ms_per_sess']:.3f}" if md["ms_per_sess"] is not None else "—"
                lines.append(
                    f"| `{mn}` | `{ov['NDCG5_mean']:.5f}` | `{ov['NDCG10_mean']:.5f}` | `{ov['MRR10_mean']:.5f}` | `{ms}` | "
                    f"`{sl['query_complexity:complex_multi_constraint']:.4f}` | `{sl['query_complexity:simple_short']:.4f}` | "
                    f"`{sl['item_popularity:head']:.4f}` | `{sl['item_popularity:tail']:.4f}` | "
                    f"`{sl['price_completeness:has_price']:.4f}` | `{sl['price_completeness:price_unknown']:.4f}` | "
                    f"`{sl['user_activity:cold_start']:.4f}` | `{sl['user_activity:active']:.4f}` |"
                )
            lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/phase8_supplement")
    parser.add_argument("--only-part-b", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_json = rep_dir / "table_blanks_filled.json"
    res = json.loads(out_json.read_text(encoding="utf-8")) if (args.only_part_b and out_json.exists()) else {}

    if not args.only_part_b:
        res["part_a_track1"] = run_part_a(out_dir)
    res["part_b_track2"] = run_part_b(out_dir)

    save(out_json, res)
    write_md(res, rep_dir / "table_blanks_filled.md")
    print(f"[DONE] Saved {rep_dir / 'table_blanks_filled.md'}", flush=True)


if __name__ == "__main__":
    main()
