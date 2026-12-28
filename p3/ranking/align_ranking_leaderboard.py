#!/usr/bin/env python3
"""Track 2 Leaderboard: Evaluate and rank all baselines and Ours under the exact
Phase 3-4 locked 4-pool protocol (union, exposure, B4, Ours).

Includes:
  - Hard prediction invariants (shape == 118,532, finite, [0, 1]).
  - Hard pool population assertions:
      exposure=(118532, 2043), B4=(8596, 507), Ours=(8212, 508), union=(9960, 588).
  - Phase 3-4 regression gate on frozen D6/D7 union 5-seed mean CTR-GAUC:
      D6 == 0.54821 (±1e-5), D7 == 0.56640 (±1e-5).
  - 5-seed averaged per-session AUC paired Bootstrap (10,000 reps) + Holm correction.
  - 4 diagnostic slices (query_complexity, item_popularity, price_completeness, user_activity).
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

from paired_metrics import S, bootstrap, check, evaluate
from robust_features import saturation

SEEDS = [42, 2026, 3407, 1234, 5678]
EXPECTED_POOL_COUNTS = {
    "exposure": (118532, 2043),
    "B4": (8596, 507),
    "Ours": (8212, 508),
    "union": (9960, 588),
}
REGRESSION_D6_UNION = 0.54821
REGRESSION_D7_UNION = 0.56640
REGRESSION_TOL = 1e-5


def validate_prediction_vector(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    """Validate prediction shape, finiteness, and [0, 1] probability bounds."""
    p = np.asarray(arr, dtype=np.float64).reshape(-1)
    check(len(p) == expected_len, f"{name}: length mismatch {len(p)} != {expected_len}")
    check(np.isfinite(p).all(), f"{name}: contains NaN or Inf")
    check(bool((p >= 0.0).all() and (p <= 1.0).all()), f"{name}: predictions out of [0, 1]")
    return p


def load_model_pred_pair(path: Path, expected_len: int, name: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load pred.npy (shape N, (N, 1), or (N, 2)) into (p_ctr, p_ctcvr_or_None)."""
    arr = np.load(path)
    if arr.ndim == 1:
        return validate_prediction_vector(arr, expected_len, name), None
    if arr.ndim == 2 and arr.shape[1] == 1:
        return validate_prediction_vector(arr[:, 0], expected_len, name), None
    if arr.ndim == 2 and arr.shape[1] >= 2:
        p = validate_prediction_vector(arr[:, 0], expected_len, f"{name}[ctr]")
        buy = validate_prediction_vector(arr[:, 1], expected_len, f"{name}[ctcvr]")
        return p, buy
    raise ValueError(f"{name}: unsupported prediction shape {arr.shape}")


def pool_panels(r: pd.DataFrame):
    """Exact Phase 3-4 panel definitions."""
    yield "exposure", r
    yield "B4", r[r.b.notna()]
    yield "Ours", r[r.o.notna()]
    yield "union", r[r.jaccard.notna()]


def measure_pool(f: pd.DataFrame, p: np.ndarray, buy: Optional[np.ndarray]):
    x = p[f.index]
    b = None if buy is None else buy[f.index]
    y = f.is_clicked
    info, per = evaluate(f, x, b)
    info.update(
        AUC=float(roc_auc_score(y, x)) if y.nunique() > 1 else None,
        Brier=float(np.mean((y - x) ** 2)),
        saturation=float(saturation(x)),
    )
    return info, per


def run_aligned_evaluation(
    r: pd.DataFrame,
    model_preds: Dict[str, List[Tuple[str, np.ndarray, Optional[np.ndarray]]]],
    model_timings: Optional[Dict[str, Dict]] = None,
    reps: int = 10000,
    enforce_counts: bool = True,
    enforce_regression: bool = True,
) -> Tuple[Dict, Dict, pd.DataFrame]:
    """Evaluate all loaded models on the 4 locked pools and run paired Bootstrap."""
    expected_len = len(r)
    summary_rows: List[Dict] = []
    slice_rows: List[Dict] = []
    per_session_stats: Dict[Tuple[str, str], List[pd.DataFrame]] = {}

    for model_name, seed_entries in model_preds.items():
        for seed_tag, p, buy in seed_entries:
            validate_prediction_vector(p, expected_len, f"{model_name}-{seed_tag}")
            for pool, f in pool_panels(r):
                if f.empty:
                    continue
                info, per = measure_pool(f, p, buy)
                if enforce_counts and pool in EXPECTED_POOL_COUNTS:
                    check(
                        (info["rows"], info["mixed"]) == EXPECTED_POOL_COUNTS[pool],
                        f"Pool {pool} mismatch for {model_name}-{seed_tag}: "
                        f"{(info['rows'], info['mixed'])} != {EXPECTED_POOL_COUNTS[pool]}",
                    )
                summary_rows.append({"model": model_name, "seed": seed_tag, "pool": pool, **info})
                per_session_stats.setdefault((pool, model_name), []).append(per)

                if pool in ("union", "exposure"):
                    for field in ("query_complexity", "item_popularity", "price_completeness", "user_activity"):
                        if field not in f.columns:
                            continue
                        for level, g in f.groupby(field, dropna=False):
                            if len(g) < 2:
                                continue
                            s_info, _ = measure_pool(g, p, buy)
                            slice_rows.append(
                                {
                                    "model": model_name,
                                    "seed": seed_tag,
                                    "pool": pool,
                                    "field": field,
                                    "level": str(level),
                                    **s_info,
                                }
                            )

    summary_df = pd.DataFrame(summary_rows)
    slices_df = pd.DataFrame(slice_rows)

    # Aggregate mean/std across seeds per (pool, model)
    leaderboard: Dict[str, List[Dict]] = {}
    metrics_cols = ["GAUC", "AUC", "NDCG5", "NDCG10", "MRR10", "CTCVR_GAUC", "ECE", "LogLoss", "saturation"]
    for pool in ("union", "exposure", "B4", "Ours"):
        sub = summary_df[summary_df["pool"] == pool]
        if sub.empty:
            continue
        rows_out = []
        for model_name, g in sub.groupby("model"):
            rec: Dict = {
                "model": model_name,
                "n_seeds": int(len(g)),
                "rows": int(g["rows"].iloc[0]),
                "mixed": int(g["mixed"].iloc[0]),
            }
            for col in metrics_cols:
                if col in g.columns and g[col].notna().any():
                    rec[f"{col}_mean"] = float(g[col].mean())
                    rec[f"{col}_std"] = float(g[col].std(ddof=0)) if len(g) > 1 else 0.0
                else:
                    rec[f"{col}_mean"] = None
                    rec[f"{col}_std"] = None
            if model_timings and model_name in model_timings:
                rec["timing"] = model_timings[model_name]
            rows_out.append(rec)
        rows_out.sort(key=lambda x: x["GAUC_mean"] if x["GAUC_mean"] is not None else -1.0, reverse=True)
        for idx, rec in enumerate(rows_out, 1):
            rec["rank"] = idx
        leaderboard[pool] = rows_out

    # Regression gate against reported Phase 3-4 values
    if enforce_regression and "union" in leaderboard:
        by_m = {x["model"]: x["GAUC_mean"] for x in leaderboard["union"]}
        if "B10_PLE_base_D6" in by_m:
            diff_d6 = abs(by_m["B10_PLE_base_D6"] - REGRESSION_D6_UNION)
            check(
                diff_d6 <= REGRESSION_TOL,
                f"D6 union GAUC regression mismatch: got {by_m['B10_PLE_base_D6']:.6f}, expected {REGRESSION_D6_UNION}",
            )
        if "Ours_PLE_R3_BCE_D7" in by_m:
            diff_d7 = abs(by_m["Ours_PLE_R3_BCE_D7"] - REGRESSION_D7_UNION)
            check(
                diff_d7 <= REGRESSION_TOL,
                f"D7 union GAUC regression mismatch: got {by_m['Ours_PLE_R3_BCE_D7']:.6f}, expected {REGRESSION_D7_UNION}",
            )

    # Seed-averaged paired Bootstrap (10,000 reps) + Holm correction
    bootstrap_out: Dict[str, Dict] = {}
    for pool in ("union", "exposure", "B4", "Ours"):
        avg = {
            m: pd.concat(dfs).groupby(level=0).mean()
            for (p, m), dfs in per_session_stats.items()
            if p == pool
        }
        if not avg:
            continue
        pairs: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}
        if "Ours_PLE_R3_BCE_D7" in avg:
            ref = avg["Ours_PLE_R3_BCE_D7"]
            for m in sorted(avg.keys()):
                if m == "Ours_PLE_R3_BCE_D7":
                    continue
                pairs[f"Ours_PLE_R3_BCE_D7 - {m}"] = (ref, avg[m])
        for alt in ("Ours_PLE_R3_RankNet_E3", "Ours_PLE_R3_LambdaRank_E7"):
            if alt in avg:
                if "B10_PLE_base_D6" in avg:
                    pairs[f"{alt} - B10_PLE_base_D6"] = (avg[alt], avg["B10_PLE_base_D6"])
                if "B7_LLM_Listwise" in avg:
                    pairs[f"{alt} - B7_LLM_Listwise"] = (avg[alt], avg["B7_LLM_Listwise"])
        if pairs:
            bootstrap_out[pool] = bootstrap(pairs, reps)

    payload = {
        "protocol": "Phase 3-4 locked 4-pool protocol (3.46M train, 5 seeds, zeroed log_item_imp & item_hist_ctr, 10000x paired Bootstrap + Holm)",
        "leaderboard": leaderboard,
        "bootstrap": bootstrap_out,
    }
    return payload, bootstrap_out, slices_df


def render_ranking_markdown(payload: Dict, bootstrap_out: Dict) -> str:
    """Render Track 2 aligned ranking leaderboard markdown."""
    lines = [
        "# Track 2：精排与协同重排同口径排行榜",
        "",
        "> 评测口径：Phase 3-4 锁定协议（`3,464,297` 条完整请求训练曝光、`386,962` 条时间切分验证曝光、`5` 种子、全训练期商品曝光数与历史 CTR 置零）。配对检验为 `10,000` 次请求级 Bootstrap + Holm 校正。`B7` 为零样本单次确定性推理（1 组预测）。",
        "",
    ]
    for pool, title in (
        ("union", "1. 主池：统一召回曝光并集（`union`, `9,960` 行 / `588` 混合请求）"),
        ("exposure", "2. 辅池：4K 子集全部历史曝光（`exposure`, `118,532` 行 / `2,043` 混合请求）"),
    ):
        rows = payload.get("leaderboard", {}).get(pool, [])
        if not rows:
            continue
        bs_pool = bootstrap_out.get(pool, {})
        lines.extend([
            f"## {title}",
            "",
            "| 排名 | 方法 | 种子数 | CTR-GAUC (mean±std) | CTR-AUC | NDCG@10 | CTCVR-GAUC | ECE ↓ | LogLoss ↓ | 饱和率 ↓ | ΔGAUC (D7−M) | 95% CI | Holm p |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for rec in rows:
            m = rec["model"]
            g_str = f"`{rec['GAUC_mean']:.5f}±{rec['GAUC_std']:.5f}`" if rec["n_seeds"] > 1 else f"`{rec['GAUC_mean']:.5f}`"
            auc_s = f"`{rec['AUC_mean']:.5f}`" if rec["AUC_mean"] is not None else "—"
            ndcg_s = f"`{rec['NDCG10_mean']:.5f}`" if rec["NDCG10_mean"] is not None else "—"
            ctcvr_s = f"`{rec['CTCVR_GAUC_mean']:.5f}`" if rec["CTCVR_GAUC_mean"] is not None else "—"
            ece_s = f"`{rec['ECE_mean']:.5f}`" if rec["ECE_mean"] is not None else "—"
            ll_s = f"`{rec['LogLoss_mean']:.5f}`" if rec["LogLoss_mean"] is not None else "—"
            sat_s = f"`{rec['saturation_mean']*100:.2f}%`" if rec["saturation_mean"] is not None else "—"
            bs = bs_pool.get(f"Ours_PLE_R3_BCE_D7 - {m}")
            d_s = f"`{bs['delta']:+.5f}`" if bs else "—"
            ci_s = f"`[{bs['ci'][0]:+.5f}, {bs['ci'][1]:+.5f}]`" if bs else "—"
            p_s = f"`{bs['holm']:.5f}`" if bs else "—"
            lines.append(
                f"| {rec['rank']} | **{m}** | {rec['n_seeds']} | {g_str} | {auc_s} | {ndcg_s} | {ctcvr_s} | {ece_s} | {ll_s} | {sat_s} | {d_s} | {ci_s} | {p_s} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default="runs/phase3_4/full-v1")
    parser.add_argument("--aligned-dir", default="runs/aligned_eval")
    parser.add_argument("--b7-pred", default="data/processed/agent_outputs/tier2_llm_preds_test.npy")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-regression", action="store_true")
    args = parser.parse_args()

    from unified_rerank import D, F, audit, load_split, pools

    p34_dir = Path(args.p34_dir)
    out_dir = Path(args.aligned_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r_base = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    r = pools(r_base, p34_dir)
    n_expected = len(r)

    model_preds: Dict[str, List[Tuple[str, np.ndarray, Optional[np.ndarray]]]] = {}
    model_timings: Dict[str, Dict] = {}

    # 1. Frozen B7 (Pure LLM Listwise)
    b7_path = Path(args.b7_pred)
    if b7_path.exists():
        b7_p = validate_prediction_vector(np.load(b7_path), n_expected, "B7_LLM_Listwise")
        model_preds["B7_LLM_Listwise"] = [("single", b7_p, b7_p)]

    # 2. Frozen Phase 3-4 models
    p34_map = {
        "B10_PLE_base_D6": "D6",
        "Ours_PLE_R3_BCE_D7": "D7",
        "Ours_PLE_R3_RankNet_E3": "E3",
        "Ours_PLE_R3_LambdaRank_E7": "E7",
    }
    for display_name, prefix in p34_map.items():
        entries = []
        t_list = []
        for seed in SEEDS:
            pp = p34_dir / f"{prefix}-{seed}" / "pred.npy"
            if not pp.exists():
                continue
            p, buy = load_model_pred_pair(pp, n_expected, f"{display_name}-{seed}")
            entries.append((str(seed), p, buy))
            tp = p34_dir / f"{prefix}-{seed}" / "timing.json"
            if tp.exists():
                t_list.append(json.loads(tp.read_text(encoding="utf-8")))
        if entries:
            model_preds[display_name] = entries
            if t_list:
                model_timings[display_name] = {
                    k: float(np.mean([x[k] for x in t_list if k in x]))
                    for k in ("batch_ms_p50", "batch_ms_p95", "rows_per_s", "request_qps")
                }

    # 3. Newly trained aligned baselines (B8 DIN, B9 DCN-V2, B10 ESMM)
    for m in ("B8_DIN_base", "B9_DCNv2_base", "B10_ESMM_base"):
        entries = []
        t_list = []
        for seed in SEEDS:
            pp = out_dir / "ranking" / f"{m}-{seed}" / "pred.npy"
            if not pp.exists():
                continue
            p, buy = load_model_pred_pair(pp, n_expected, f"{m}-{seed}")
            entries.append((str(seed), p, buy))
            tp = out_dir / "ranking" / f"{m}-{seed}" / "timing.json"
            if tp.exists():
                t_list.append(json.loads(tp.read_text(encoding="utf-8")))
        if entries:
            model_preds[m] = entries
            if t_list:
                model_timings[m] = {
                    k: float(np.mean([x[k] for x in t_list if k in x]))
                    for k in ("batch_ms_p50", "batch_ms_p95", "rows_per_s", "request_qps")
                }

    payload, bootstrap_out, slices_df = run_aligned_evaluation(
        r=r,
        model_preds=model_preds,
        model_timings=model_timings,
        reps=100 if args.smoke else args.reps,
        enforce_counts=not args.smoke,
        enforce_regression=not (args.smoke or args.skip_regression),
    )

    (out_dir / "ranking_leaderboard.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "bootstrap_aligned.json").write_text(
        json.dumps(bootstrap_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    slices_df.to_csv(out_dir / "slices_aligned.csv", index=False)
    md = render_ranking_markdown(payload, bootstrap_out)
    (out_dir / "ranking_leaderboard.md").write_text(md, encoding="utf-8")
    print(f"[Track 2] Wrote {out_dir / 'ranking_leaderboard.md'}", flush=True)


if __name__ == "__main__":
    main()
