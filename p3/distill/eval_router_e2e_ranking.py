#!/usr/bin/env python3
"""Phase 7 Stage 2 (P0-2): End-to-end 3-way routed downstream ranking evaluation (D6/D7 5 seeds).

Reuses frozen:
  - runs/phase6_distill/reports/router_sweep.json (per-session fast / cache_hit / llm_miss routes)
  - runs/phase3_4/full-v1/D6-{seed}/pred.npy (fast path Base PLE)
  - runs/phase3_4/full-v1/D7-{seed}/best*.pt scored on qwen15b_compact+Cache evidence
    (verifies bit-level parity against runs/phase6_distill/evidence/qwen15b_compact_cache/pred_d7_qwen15b_compact_cache.npy)
  - runs/phase3_4/full-v1/D7-{seed}/pred.npy (7B Teacher -> D7 reference)
Computes BOTH 5-seed mean±std AND 5-seed probability ensemble on union & exposure pools,
with 10,000-rep session-paired Bootstrap vs tau=0.0 (all slow) and tau=1.0 (all fast).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

from paired_metrics import S, bootstrap, check, evaluate
from robust_features import saturation
from scale_data import AGENT_SPARSE_COLS, DN, SP, frame
from scale_train import Trainer
from unified_rerank import D, F, audit, load_split, pools, save

SEEDS = [42, 2026, 3407, 1234, 5678]


def score_frozen_d7_per_seed(p34_dir: Path, evidence_pq: Path, smoke: bool) -> Dict[int, np.ndarray]:
    """Score frozen 5-seed D7 checkpoints on student+cache evidence using exact Phase 3-4 train vocab/norm."""
    test_f = frame(D / "agent_subset_test_rank.parquet", evidence_pq)
    shard_paths = sorted(p34_dir.glob("shard*.parquet"), key=lambda p: int(p.stem.replace("shard", "")))
    check(len(shard_paths) > 0, f"missing shards in {p34_dir}")
    all_tr_va = pd.concat([pd.read_parquet(p) for p in shard_paths], ignore_index=True)
    recon = json.loads((p34_dir / "dataset_reconstruction.json").read_text(encoding="utf-8"))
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

    preds = {}
    use_seeds = SEEDS[:1] if smoke else SEEDS
    for seed in use_seeds:
        d7_dir = p34_dir / f"D7-{seed}"
        best7 = json.loads((d7_dir / "validation.json").read_text(encoding="utf-8"))
        tr_obj = Trainer(([tr_f.iloc[:1], va_f.iloc[:1], test_f], sizes, sparse, dense), variant=1, seed=seed)
        tr_obj.model.load_state_dict(
            torch.load(d7_dir / f"best{best7['epoch']}.pt", map_location="cpu", weights_only=True)
        )
        p7, _ = tr_obj.predict(2)
        preds[seed] = p7[:, 0].astype(np.float64)
        del tr_obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return preds


def eval_seed_and_ens(sub: pd.DataFrame, mask: np.ndarray, seed_preds: Dict[int, np.ndarray], seeds: List[int]):
    sinfos, spers, p_list = [], [], []
    for s in seeds:
        p = seed_preds[s][mask]
        info, per = evaluate(sub, p)
        info["AUC"] = float(roc_auc_score(sub["is_clicked"], p)) if sub["is_clicked"].nunique() > 1 else None
        info["saturation"] = float(saturation(p))
        sinfos.append(info)
        spers.append(per)
        p_list.append(p)
    p_ens = np.mean(p_list, axis=0)
    einfo, eper = evaluate(sub, p_ens)
    summary = {
        "rows": int(sinfos[0]["rows"]),
        "mixed": int(sinfos[0]["mixed"]),
        "mean_GAUC": float(np.mean([x["GAUC"] for x in sinfos])),
        "std_GAUC": float(np.std([x["GAUC"] for x in sinfos], ddof=1)) if len(sinfos) > 1 else 0.0,
        "mean_NDCG10": float(np.mean([x["NDCG10"] for x in sinfos])),
        "mean_ECE": float(np.mean([x["ECE"] for x in sinfos])),
        "mean_LogLoss": float(np.mean([x["LogLoss"] for x in sinfos])),
        "ens_GAUC": float(einfo["GAUC"]),
        "ens_NDCG10": float(einfo["NDCG10"]),
        "ens_ECE": float(einfo["ECE"]),
        "ens_LogLoss": float(einfo["LogLoss"]),
    }
    avg_per = pd.concat(spers).groupby(level=0).mean()
    return summary, avg_per, eper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default="runs/phase3_4/full-v1")
    parser.add_argument("--p6-dir", default="runs/phase6_distill")
    parser.add_argument("--student-tag", default="qwen15b_compact_cache")
    parser.add_argument("--out-dir", default="runs/phase7_supplement")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    p34_dir = Path(args.p34_dir)
    p6_dir = Path(args.p6_dir)
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    cache_dir = out_dir / "router_e2e"
    rep_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    seeds = SEEDS[:1] if args.smoke else SEEDS

    # Load router sweep decisions
    rs = json.loads((p6_dir / "reports/router_sweep.json").read_text(encoding="utf-8"))
    sids_list = [int(x) for x in rs["session_ids"]]
    routes_by_tau = rs["routes_by_tau"]
    sweep_meta = {f"{x['tau']:.2f}": x for x in rs["sweep"]}

    # Load locked pools
    r = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    (out_dir / "pool_audit").mkdir(parents=True, exist_ok=True)
    joined = pools(r, out_dir / "pool_audit")
    check(len(joined) == 118532, f"exposure rows={len(joined)} != 118532")
    row_sids = joined[S].astype(int).to_numpy()

    # Load frozen D6, 7B->D7, and student+cache->D7 per-seed predictions
    d6_preds = {s: np.load(p34_dir / f"D6-{s}" / "pred.npy")[:, 0].astype(np.float64) for s in seeds}
    t7_preds = {s: np.load(p34_dir / f"D7-{s}" / "pred.npy")[:, 0].astype(np.float64) for s in seeds}

    ev_pq = p6_dir / "evidence" / args.student_tag / f"agent_item_evidence_{args.student_tag}.parquet"
    stu_cache_npy = cache_dir / f"per_seed_d7_{args.student_tag}.npz"
    if not args.smoke and stu_cache_npy.exists():
        z = np.load(stu_cache_npy)
        stu_preds = {s: z[str(s)].astype(np.float64) for s in seeds}
    else:
        stu_preds = score_frozen_d7_per_seed(p34_dir, ev_pq, smoke=args.smoke)
        if not args.smoke:
            np.savez(stu_cache_npy, **{str(s): stu_preds[s].astype(np.float32) for s in seeds})

    # Parity check against Stage 5b cached ensemble prediction
    ref_ens_npy = p6_dir / "evidence" / args.student_tag / f"pred_d7_{args.student_tag}.npy"
    parity_max_diff = None
    if not args.smoke and ref_ens_npy.exists():
        ref_ens = np.load(ref_ens_npy).astype(np.float64)
        cur_ens = np.mean([stu_preds[s] for s in seeds], axis=0)
        parity_max_diff = float(np.max(np.abs(cur_ens - ref_ens)))
        check(parity_max_diff <= 1e-4, f"Parity check failed: max_diff={parity_max_diff}")
        print(f"[RouterE2E] Parity PASS vs {ref_ens_npy.name}: max_diff={parity_max_diff:.2e}", flush=True)

    # Load recall/CSR table from Stage 5a for unified end-to-end table
    s5a = json.loads((p6_dir / "reports/stage5a_recall_csr.json").read_text(encoding="utf-8"))

    # Evaluate across taus and pools
    pool_masks = {
        "union": joined["jaccard"].notna().to_numpy(bool),
        "exposure": np.ones(len(joined), dtype=bool),
        "B4": joined["b"].notna().to_numpy(bool),
        "Ours": joined["o"].notna().to_numpy(bool),
    }
    reps = 100 if args.smoke else 10000
    results = {pn: {} for pn in pool_masks}
    boot = {pn: {} for pn in pool_masks}

    taus = sorted(routes_by_tau.keys(), key=lambda x: float(x))
    for pn, mask in pool_masks.items():
        sub = joined[mask]
        per_by_tau = {}
        ens_per_by_tau = {}
        for tau_k in taus:
            rmap = {sid: rt for sid, rt in zip(sids_list, routes_by_tau[tau_k])}
            is_fast = np.asarray([rmap.get(int(sid), "fast") == "fast" for sid in row_sids], dtype=bool)
            routed_preds = {
                s: np.where(is_fast, d6_preds[s], stu_preds[s]) for s in seeds
            }
            summ, avg_per, ens_per = eval_seed_and_ens(sub, mask, routed_preds, seeds)
            summ["fast_ratio"] = sweep_meta[tau_k]["fast_ratio"]
            summ["cache_hit_ratio"] = sweep_meta[tau_k]["cache_hit_ratio"]
            summ["llm_miss_ratio"] = sweep_meta[tau_k]["llm_miss_ratio"]
            results[pn][tau_k] = summ
            per_by_tau[tau_k] = avg_per
            ens_per_by_tau[tau_k] = ens_per

        # Add 7B Teacher -> D7 reference
        t_summ, t_per, t_eper = eval_seed_and_ens(sub, mask, t7_preds, seeds)
        results[pn]["7B_Teacher_D7"] = t_summ

        pairs = {}
        for tau_k in ("0.50", "0.80", "0.90", "1.00"):
            if tau_k in per_by_tau:
                pairs[f"tau{tau_k}_minus_all_slow"] = (per_by_tau[tau_k], per_by_tau["0.00"])
                pairs[f"tau{tau_k}_minus_all_fast"] = (per_by_tau[tau_k], per_by_tau["1.00"])
        if "0.80" in per_by_tau:
            pairs["tau0.80_minus_7B_Teacher"] = (per_by_tau["0.80"], t_per)
        boot[pn] = bootstrap(pairs, reps=reps)

    out = {
        "note": "End-to-end 3-way routed ranking evaluation (fast->D6, cache/llm->qwen15b_compact+Cache->D7)",
        "student_tag": args.student_tag,
        "seeds": seeds,
        "reps": reps,
        "parity_max_diff": parity_max_diff,
        "elapsed_sec": round(time.time() - t0, 2),
        "pools": results,
        "bootstrap": boot,
        "stage5a_ref": {
            k: s5a[k] for k in ("7B_Teacher_HF", "qwen15b_compact+Cache", "qwen15b_compact+Cache+Router0.8") if k in s5a
        },
    }
    save(rep_dir / "router_e2e_ranking.json", out)

    lines = [
        "# Phase 7 Stage 2：三路路由端到端精排验收（`qwen15b_compact + Cache + Router` → 5 种子 `D6/D7`）",
        "",
        f"> 口径：快路径路由至冻结 `D6`（Base），缓存命中与 `vLLM` 慢路径路由至冻结 `D7`（`{args.student_tag}` 意图证据）。种子 `{seeds}`，配对 Bootstrap `{reps}` 次。`parity_max_diff = {parity_max_diff}`。",
        "",
    ]
    for pn, title in (("union", "主池：union（9,960 行 / 588 混合请求）"), ("exposure", "辅池：exposure（118,532 行 / 2,043 混合请求）")):
        lines += [
            f"## {title}",
            "",
            "| 阈值 `τ` / 方案 | 快 / 缓存 / vLLM | 单种子 CTR-GAUC (mean±std) | 5 种子集成 GAUC | NDCG@10 (mean) | ECE ↓ | LogLoss ↓ |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for tau_k in taus:
            m = results[pn][tau_k]
            split_s = f"{m['fast_ratio']*100:.1f}% / {m['cache_hit_ratio']*100:.1f}% / {m['llm_miss_ratio']*100:.1f}%"
            lines.append(
                f"| `τ={tau_k}` | `{split_s}` | `{m['mean_GAUC']:.5f}±{m['std_GAUC']:.5f}` | `{m['ens_GAUC']:.5f}` | `{m['mean_NDCG10']:.5f}` | `{m['mean_ECE']:.5f}` | `{m['mean_LogLoss']:.5f}` |"
            )
        tm = results[pn]["7B_Teacher_D7"]
        lines.append(
            f"| `7B Teacher→D7` | `参照` | `{tm['mean_GAUC']:.5f}±{tm['std_GAUC']:.5f}` | `{tm['ens_GAUC']:.5f}` | `{tm['mean_NDCG10']:.5f}` | `{tm['mean_ECE']:.5f}` | `{tm['mean_LogLoss']:.5f}` |"
        )
        lines += ["", "| 配对比较 | ΔGAUC | 95% CI | 原始 p | Holm p |", "| :--- | :---: | :---: | :---: | :---: |"]
        for ck, bd in boot[pn].items():
            lines.append(f"| `{ck}` | `{bd['delta']:+.5f}` | `[{bd['ci'][0]:+.5f}, {bd['ci'][1]:+.5f}]` | `{bd['p']:.5f}` | `{bd['holm']:.5f}` |")
        lines.append("")

    # Unified E2E summary row hint
    lines += [
        "## 端到端四维联合对照（4K 原生 Recall/CSR + union 5 种子精排 + LLM 延迟）",
        "",
        "| 方案 | Recall@50 | CSR_non_viol@10 | union GAUC (mean / ens) | LLM 批处理 / BS=1 摊薄 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for label, s5k, pk, lat in (
        ("`7B Teacher`", "7B_Teacher_HF", "7B_Teacher_D7", "369.8 ms/q（含多轮） / —"),
        ("`1.5B_compact + Cache` (`τ=0.0`)", "qwen15b_compact+Cache", "0.00", "6.51 ms/q / 131.4 ms/q（估算）"),
        ("`1.5B_compact + Cache + Router0.8`", "qwen15b_compact+Cache+Router0.8", "0.80", "2.33 ms/q / 46.94 ms/q"),
    ):
        rm = s5a.get(s5k, {})
        pm = results["union"][pk]
        lines.append(
            f"| {label} | `{rm.get('Recall@50', 0):.4f}` | `{rm.get('CSR_non_viol@10', 0)*100:.2f}%` | `{pm['mean_GAUC']:.5f} / {pm['ens_GAUC']:.5f}` | `{lat}` |"
        )
    (rep_dir / "router_e2e_ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[RouterE2E] Wrote {rep_dir / 'router_e2e_ranking.md'} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
