#!/usr/bin/env python3
"""Phase 7 Stage 3 (P1): 6-group Agent feature leave-one-group-out ablation under D7 (BCE).

Reads frozen Phase 3-4 shards read-only (never modifies runs/phase3_4/full-v1/).
Trains & replays PLE (obj=0, BCE) for variants v in [2, 3, 4, 5, 6, 7] across
5 locked seeds [42, 2026, 3407, 1234, 5678] at full 3.46M request scale.
Compares against frozen D7 (full R3 BCE) and D6 (Base BCE) on union & exposure pools
with 10,000-rep session-paired Bootstrap + Holm correction.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

from paired_metrics import S, bootstrap, check, evaluate
from robust_features import saturation
from robust_queue import read
from scale_data import DN, SP, Y, encode, frame as build_frame
from scale_loss import DROP
from scale_train import Trainer
from unified_rerank import D, F, K, audit, load_split, pools, save

SEEDS = [42, 2026, 3407, 1234, 5678]
DEFAULT_P34 = Path("runs/phase3_4/full-v1")
VARIANTS = [2, 3, 4, 5, 6, 7]
VARIANT_NAMES = {
    2: "wo_budget",
    3: "wo_three_state",
    4: "wo_intent",
    5: "wo_tool_behavior",
    6: "wo_confidence",
    7: "wo_price_missing",
}
REGRESSION_D6_UNION = 0.54821
REGRESSION_D7_UNION = 0.56640
REGRESSION_TOL = 1e-5


def load_p34_data(p34_dir: Path, out_dir: Path, smoke: bool):
    recon = read(p34_dir / "dataset_reconstruction.json")
    counts = [int(s[1]) for s in recon["scales"]]
    shard_paths = sorted(p34_dir.glob("shard*.parquet"), key=lambda p: int(p.stem.replace("shard", "")))
    check(len(shard_paths) > 0, f"No shard*.parquet found in {p34_dir}")
    data = pd.concat([pd.read_parquet(p) for p in shard_paths], ignore_index=True)

    r = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    audit_dir = out_dir / "pool_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    joined = pools(r, audit_dir)
    check(len(joined) == 118532, f"exposure rows={len(joined)} != 118532")
    check(int(joined["jaccard"].notna().sum()) == 9960, "union rows != 9960")

    test = build_frame(D / "agent_subset_test_rank.parquet", D / "agent_outputs/agent_item_evidence_test.parquet")
    check(np.array_equal(test[K + Y], r[K + Y]), "test key/label mismatch")

    if smoke:
        train_lim = min(8000, counts[-1])
        val_start = counts[-1]
        val_end = min(len(data), val_start + 2000)
        data = pd.concat([data.iloc[:train_lim], data.iloc[val_start:val_end]], ignore_index=True)
        counts = [min(1500, train_lim), min(2500, train_lim), min(4000, train_lim), train_lim]

    encoded = encode(data, counts, test, 3)
    return encoded, joined, counts


def eval_predictions_by_pool(joined: pd.DataFrame, preds_by_seed: Dict[int, np.ndarray], seeds: List[int]):
    pool_masks = {
        "union": joined["jaccard"].notna().to_numpy(bool),
        "exposure": np.ones(len(joined), dtype=bool),
        "B4": joined["b"].notna().to_numpy(bool),
        "Ours": joined["o"].notna().to_numpy(bool),
    }
    pool_metrics = {}
    pool_pers = {}
    for pname, mask in pool_masks.items():
        sub = joined[mask]
        seed_infos = []
        pers = []
        p_ctrs = []
        for s in seeds:
            arr = preds_by_seed[s]
            p = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64)[mask]
            buy = np.asarray(arr[:, 1], dtype=np.float64)[mask] if (arr.ndim == 2 and arr.shape[1] >= 2) else None
            info, per = evaluate(sub, p, buy)
            info["AUC"] = float(roc_auc_score(sub["is_clicked"], p)) if sub["is_clicked"].nunique() > 1 else None
            info["saturation"] = float(saturation(p))
            seed_infos.append(info)
            pers.append(per)
            p_ctrs.append(p)
        avg_per = pd.concat(pers).groupby(level=0).mean()
        ens_info, _ = evaluate(sub, np.mean(p_ctrs, axis=0))
        summary = {}
        for k in ("GAUC", "AUC", "NDCG10", "MRR10", "CTCVR_GAUC", "ECE", "LogLoss", "saturation"):
            vals = [x[k] for x in seed_infos if x.get(k) is not None]
            if vals:
                summary[f"{k}_mean"] = float(np.mean(vals))
                summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary["rows"] = int(seed_infos[0]["rows"])
        summary["mixed"] = int(seed_infos[0]["mixed"])
        summary["ens_GAUC"] = float(ens_info["GAUC"])
        summary["ens_NDCG10"] = float(ens_info["NDCG10"])
        summary["ens_ECE"] = float(ens_info["ECE"])
        summary["ens_LogLoss"] = float(ens_info["LogLoss"])
        pool_metrics[pname] = summary
        pool_pers[pname] = avg_per
    return pool_metrics, pool_pers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default=str(DEFAULT_P34))
    parser.add_argument("--out-dir", default="runs/phase7_supplement")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--variants", default=",".join(map(str, VARIANTS)))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    p34_dir = Path(args.p34_dir)
    out_dir = Path(args.out_dir)
    abl_dir = out_dir / "bce_ablation"
    rep_dir = out_dir / "reports"
    abl_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    variants = [int(v) for v in args.variants.split(",") if v.strip()]
    if args.smoke:
        seeds = seeds[:1]
        variants = variants[:2]

    def status(stage, **kwargs):
        info = dict(stage=stage, **kwargs)
        save(abl_dir / "status.json", info)
        if stage in ("training", "trained", "test", "complete"):
            print(f"[BCE-Ablation] {stage} {kwargs}", flush=True)

    encoded, joined, counts = load_p34_data(p34_dir, out_dir, smoke=args.smoke)
    print(f"[BCE-Ablation] Loaded scale=3 data: train={counts[-1]:,}, val={len(encoded[0][1]):,}, test={len(encoded[0][2]):,}", flush=True)

    d6_preds = {s: np.load(p34_dir / f"D6-{s}" / "pred.npy") for s in seeds}
    d7_preds = {s: np.load(p34_dir / f"D7-{s}" / "pred.npy") for s in seeds}
    d6_metrics, d6_pers = eval_predictions_by_pool(joined, d6_preds, seeds)
    d7_metrics, d7_pers = eval_predictions_by_pool(joined, d7_preds, seeds)
    if not args.smoke and set(seeds) == set(SEEDS):
        check(
            abs(d6_metrics["union"]["GAUC_mean"] - REGRESSION_D6_UNION) <= REGRESSION_TOL,
            f"D6 regression failed: {d6_metrics['union']['GAUC_mean']:.6f} vs {REGRESSION_D6_UNION}",
        )
        check(
            abs(d7_metrics["union"]["GAUC_mean"] - REGRESSION_D7_UNION) <= REGRESSION_TOL,
            f"D7 regression failed: {d7_metrics['union']['GAUC_mean']:.6f} vs {REGRESSION_D7_UNION}",
        )
        print(
            f"[BCE-Ablation] Regression gate PASS: D6={d6_metrics['union']['GAUC_mean']:.5f}, "
            f"D7={d7_metrics['union']['GAUC_mean']:.5f}",
            flush=True,
        )

    all_models = {"D6_Base_BCE": (d6_metrics, d6_pers), "D7_Full_R3_BCE": (d7_metrics, d7_pers)}
    for v in variants:
        label = f"F{v}_bce"
        v_preds = {}
        for seed in seeds:
            run_dir = abl_dir / f"{label}-{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            if args.resume and (run_dir / "pred.npy").exists() and (run_dir / "timing.json").exists():
                print(f"[SKIP] {label}-{seed} already completed.", flush=True)
            else:
                tr = Trainer(encoded, variant=v, seed=seed)
                if not (args.resume and (run_dir / "validation.json").exists()):
                    status("training", task=run_dir.name, variant=v, dropped=DROP[v], seed=seed)
                    best = tr.fit(run_dir, seed=seed, obj=0, smoke=args.smoke, status=status)
                    status("trained", task=run_dir.name, epoch=best["epoch"], gauc=round(best["GAUC"], 5), sec=round(best["seconds"], 1))
                status("test", task=run_dir.name)
                tr.replay(run_dir)
                del tr
            v_preds[seed] = np.load(run_dir / "pred.npy")
            check(len(v_preds[seed]) == len(joined), f"{label}-{seed} length mismatch")
        m, p = eval_predictions_by_pool(joined, v_preds, seeds)
        all_models[f"{label}_{VARIANT_NAMES[v]}"] = (m, p)

    reps = 100 if args.smoke else 10000
    boot_by_pool = {}
    for pname in ("union", "exposure", "B4", "Ours"):
        pairs = {}
        d7_per = all_models["D7_Full_R3_BCE"][1][pname]
        for v in variants:
            name = f"F{v}_bce_{VARIANT_NAMES[v]}"
            pairs[f"D7_minus_{name}"] = (d7_per, all_models[name][1][pname])
        res = bootstrap(pairs, reps=reps)
        d7_d6 = bootstrap({"D7_minus_D6": (d7_per, all_models["D6_Base_BCE"][1][pname])}, reps=reps)["D7_minus_D6"]
        boot_by_pool[pname] = {"ablations_holm": res, "D7_minus_D6_ref": d7_d6}

    out = {
        "note": "6-group Agent feature leave-one-group-out ablation under D7 (PLE R3 BCE, 3.46M train)",
        "seeds": seeds,
        "smoke": args.smoke,
        "reps": reps,
        "dropped_cols": {f"F{v}_bce_{VARIANT_NAMES[v]}": DROP[v] for v in variants},
        "elapsed_sec": round(time.time() - t0, 2),
        "models": {k: v[0] for k, v in all_models.items()},
        "bootstrap": boot_by_pool,
    }
    save(rep_dir / "bce_ablation.json", out)

    lines = [
        "# Phase 7 Stage 3：最佳目标 D7 (BCE) 6 组特征消融（3.46M 全量 × 5 种子）",
        "",
        f"> 协议：`3,464,297` 训练曝光、`386,962` 验证曝光、种子 `{seeds}`、`obj=BCE`、`{reps}` 次请求级配对 Bootstrap + Holm 校正。正差值（`D7 − 消融`）表示**保留该组特征提升 GAUC**。",
        "",
    ]
    for pname, title in (("union", "主池：统一召回曝光并集（union, 9,960 行 / 588 混合请求）"), ("exposure", "辅池：4K 全部历史曝光（exposure, 118,532 行 / 2,043 混合请求）")):
        lines += [
            f"## {title}",
            "",
            "| 模型 / 移除特征 | CTR-GAUC (mean±std) | Ens GAUC | NDCG@10 | CTCVR-GAUC | ECE ↓ | LogLoss ↓ | 饱和率 ↓ | `D7 − 消融` ΔGAUC | 95% CI | 原始 p | Holm p |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ref_key in ("D7_Full_R3_BCE", "D6_Base_BCE"):
            mm = all_models[ref_key][0][pname]
            ctcvr = f"{mm['CTCVR_GAUC_mean']:.5f}" if "CTCVR_GAUC_mean" in mm else "—"
            if ref_key == "D6_Base_BCE":
                bd = boot_by_pool[pname]["D7_minus_D6_ref"]
                lines.append(
                    f"| `{ref_key}` | `{mm['GAUC_mean']:.5f}±{mm['GAUC_std']:.5f}` | `{mm['ens_GAUC']:.5f}` | `{mm['NDCG10_mean']:.5f}` | `{ctcvr}` | `{mm['ECE_mean']:.5f}` | `{mm['LogLoss_mean']:.5f}` | `{mm['saturation_mean']*100:.2f}%` | `{bd['delta']:+.5f}` | `[{bd['ci'][0]:+.5f}, {bd['ci'][1]:+.5f}]` | `{bd['p']:.5f}` | — |"
                )
            else:
                lines.append(
                    f"| **`{ref_key}`** | **`{mm['GAUC_mean']:.5f}±{mm['GAUC_std']:.5f}`** | `{mm['ens_GAUC']:.5f}` | `{mm['NDCG10_mean']:.5f}` | `{ctcvr}` | `{mm['ECE_mean']:.5f}` | `{mm['LogLoss_mean']:.5f}` | `{mm['saturation_mean']*100:.2f}%` | — | — | — | — |"
                )
        for v in variants:
            name = f"F{v}_bce_{VARIANT_NAMES[v]}"
            mm = all_models[name][0][pname]
            bd = boot_by_pool[pname]["ablations_holm"][f"D7_minus_{name}"]
            ctcvr = f"{mm['CTCVR_GAUC_mean']:.5f}" if "CTCVR_GAUC_mean" in mm else "—"
            lines.append(
                f"| `{name}` | `{mm['GAUC_mean']:.5f}±{mm['GAUC_std']:.5f}` | `{mm['ens_GAUC']:.5f}` | `{mm['NDCG10_mean']:.5f}` | `{ctcvr}` | `{mm['ECE_mean']:.5f}` | `{mm['LogLoss_mean']:.5f}` | `{mm['saturation_mean']*100:.2f}%` | `{bd['delta']:+.5f}` | `[{bd['ci'][0]:+.5f}, {bd['ci'][1]:+.5f}]` | `{bd['p']:.5f}` | `{bd['holm']:.5f}` |"
            )
        lines.append("")
    (rep_dir / "bce_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    status("complete", elapsed_sec=round(time.time() - t0, 1))
    print(f"[BCE-Ablation] Wrote {rep_dir / 'bce_ablation.md'}", flush=True)


if __name__ == "__main__":
    main()
