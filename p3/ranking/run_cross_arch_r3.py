#!/usr/bin/env python3
"""Phase 7 Stage 4 (P2-1): Full 3.46M cross-architecture generalization with R3 Agent features.

Reuses exact DCN-V2 (FuxiCTR) and ESMM (MixedESMM) architectures and hyperparameters
from align_baselines_train.py, expanding input columns from Base (v=0) to full R3 Agent (v=1).
Compares DCNv2_R3 / ESMM_R3 against frozen B9_DCNv2_base, B10_ESMM_base, D6, and D7
on union & exposure pools with 10,000-rep session-paired Bootstrap + Holm correction.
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
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

from paired_metrics import S, bootstrap, check, evaluate
from robust_features import saturation
from robust_queue import read
from scale_data import DN, SP, Y, encode, frame as build_frame
from unified_rerank import CFG, D, F, K, audit, load_split, pools, save

SEEDS = [42, 2026, 3407, 1234, 5678]
DEFAULT_P34 = Path("runs/phase3_4/full-v1")
DEFAULT_ALIGNED = Path("runs/aligned_eval")
REGRESSION_D6_UNION = 0.54821
REGRESSION_D7_UNION = 0.56640
REGRESSION_TOL = 1e-5


def load_r3_data(p34_dir: Path, out_dir: Path, smoke: bool):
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


def make_dcnv2_r3(sizes: Dict[str, int], ckpt_dir: Path, emb_dim: int, lr: float, seed: int, device):
    ext_dir = Path(CFG["paths"]["external_dir"])
    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DCNv2/src"))
    from fuxictr.features import FeatureMap
    from DCNv2 import DCNv2

    fmap = FeatureMap(dataset_id="aligned_DCNv2_R3", data_dir=str(ckpt_dir))
    fmap.features = {}
    for col in SP:
        fmap.features[col] = {"source": "", "type": "categorical", "vocab_size": int(sizes[col]), "padding_idx": 0}
    for col in DN:
        fmap.features[col] = {"source": "", "type": "numeric"}
    fmap.labels = ["is_clicked"]
    fmap.set_column_index()
    fmap.default_emb_dim = emb_dim

    torch.manual_seed(seed)
    model = DCNv2(
        feature_map=fmap,
        model_id=f"DCNv2_R3_{seed}",
        gpu=0 if device.type == "cuda" else -1,
        model_structure="parallel",
        parallel_dnn_hidden_units=[256, 128, 64],
        dnn_activations="ReLU",
        num_cross_layers=3,
        learning_rate=lr,
        embedding_dim=emb_dim,
        net_dropout=0.1,
        batch_norm=True,
        verbose=0,
        model_root=str(ckpt_dir / f"_fuxi_DCNv2_R3_{seed}"),
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    )
    return model.to(device)


def make_esmm_r3(sizes: Dict[str, int], emb_dim: int, seed: int, device):
    from torch_rechub.basic.features import DenseFeature, SparseFeature
    from train_multitask import MixedESMM

    torch.manual_seed(seed)
    feats = [SparseFeature(c, vocab_size=int(sizes[c]), embed_dim=emb_dim) for c in SP] + [
        DenseFeature(c) for c in DN
    ]
    return MixedESMM(feats).to(device)


def train_one(
    model_name: str,
    seed: int,
    encoded,
    out_dir: Path,
    batch_size: int,
    epochs: int,
    patience: int,
    lr: float,
    smoke: bool,
    device,
):
    t0 = time.time()
    frames, sizes, sp_all, dn_all = encoded
    tr_f, va_f, te_f = frames
    y_click = [f["is_clicked"].to_numpy(np.float32) for f in frames]
    y_buy = [f["is_purchased"].to_numpy(np.float32) for f in frames]

    model_dir = out_dir / "cross_arch" / f"{model_name}-{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    emb_dim = int(CFG["ranking"]["embed_dim"])
    is_esmm = model_name == "ESMM_R3"

    if is_esmm:
        model = make_esmm_r3(sizes, emb_dim, seed, device)
    else:
        model = make_dcnv2_r3(sizes, model_dir, emb_dim, lr, seed, device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCELoss()

    def build_batch(split_i: int, ix):
        sb = torch.from_numpy(sp_all[split_i][ix]).long().to(device, non_blocking=True)
        db = torch.from_numpy(dn_all[split_i][ix]).float().to(device, non_blocking=True)
        d = {c: sb[:, j] for j, c in enumerate(SP)}
        d.update({c: db[:, j] for j, c in enumerate(DN)})
        return d

    def predict_split(split_i: int, eval_bs: int = 2048):
        model.eval()
        n = len(frames[split_i])
        preds = []
        times = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        with torch.inference_mode():
            for s in range(0, n, eval_bs):
                e = min(s + eval_bs, n)
                t_b = time.perf_counter()
                bd = build_batch(split_i, slice(s, e))
                if is_esmm:
                    out = model(bd).float().cpu().numpy()
                else:
                    out = model(bd)["y_pred"].squeeze(-1).float().cpu().numpy().reshape(-1, 1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t_b) * 1000.0)
                preds.append(out)
        arr = np.concatenate(preds, axis=0)
        check(np.isfinite(arr).all(), f"Non-finite predictions in {model_name}-{seed}")
        timing = {
            "batch_ms_p50": float(np.median(times)),
            "batch_ms_p95": float(np.percentile(times, 95)),
            "rows_per_s": float(n * 1000.0 / max(sum(times), 1e-6)),
            "request_qps": float(frames[split_i][S].nunique() * 1000.0 / max(sum(times), 1e-6)),
        }
        return arr, timing

    best_score = -1.0
    best_epoch = 0
    best_val_info = {}
    no_imp = 0
    best_state_path = model_dir / "best.pt"
    rng = np.random.default_rng(seed)
    n_tr = len(tr_f)
    max_epochs = 1 if smoke else epochs

    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = order[s : s + batch_size]
            if len(idx) < 2:
                continue
            bd = build_batch(0, idx)
            yc = torch.from_numpy(y_click[0][idx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if is_esmm:
                yb = torch.from_numpy(y_buy[0][idx]).to(device, non_blocking=True)
                out = model(bd)
                loss = bce(torch.clamp(out[:, 0], 1e-6, 1.0 - 1e-6), yc) + bce(
                    torch.clamp(out[:, 1], 1e-6, 1.0 - 1e-6), yb
                )
            else:
                p = model(bd)["y_pred"].squeeze(-1)
                loss = bce(torch.clamp(p, 1e-6, 1.0 - 1e-6), yc)
            loss.backward()
            opt.step()

        va_pred, _ = predict_split(1)
        va_p = va_pred[:, 0]
        va_info, _ = evaluate(va_f, va_p, va_pred[:, 1] if is_esmm else None, raw=True)
        va_auc = float(roc_auc_score(y_click[1], va_p)) if len(np.unique(y_click[1])) > 1 else 0.5
        va_gauc = float(va_info["GAUC"]) if va_info["GAUC"] is not None else va_auc
        va_ll = float(log_loss(y_click[1], np.clip(va_p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        va_sat = float(saturation(va_p))
        print(
            f"[{model_name} seed={seed} ep={ep}/{max_epochs}] val_AUC={va_auc:.5f} val_GAUC={va_gauc:.5f} "
            f"val_LL={va_ll:.5f} sat={va_sat:.4f}",
            flush=True,
        )
        if va_gauc > best_score:
            best_score = va_gauc
            best_epoch = ep
            best_val_info = {
                "epoch": ep,
                "val_auc": va_auc,
                "val_gauc": va_gauc,
                "val_logloss": va_ll,
                "val_saturation": va_sat,
            }
            torch.save(model.state_dict(), best_state_path)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(torch.load(best_state_path, map_location=device, weights_only=True))
    te_pred, timing = predict_split(2)
    check(len(te_pred) == len(te_f), f"Test pred length mismatch: {len(te_pred)} vs {len(te_f)}")

    best_val_info["seconds"] = round(time.time() - t0, 2)
    np.save(model_dir / "pred.npy", te_pred.astype(np.float32))
    save(model_dir / "validation.json", best_val_info)
    save(model_dir / "timing.json", timing)
    print(f"[DONE] {model_name}-{seed} best_ep={best_epoch} val_GAUC={best_score:.5f} ({best_val_info['seconds']}s)", flush=True)


def eval_model_preds(joined: pd.DataFrame, preds_by_seed: Dict[int, np.ndarray], seeds: List[int]):
    pool_masks = {
        "union": joined["jaccard"].notna().to_numpy(bool),
        "exposure": np.ones(len(joined), dtype=bool),
        "B4": joined["b"].notna().to_numpy(bool),
        "Ours": joined["o"].notna().to_numpy(bool),
    }
    metrics, pers = {}, {}
    for pname, mask in pool_masks.items():
        sub = joined[mask]
        sinfos, spers = [], []
        for s in seeds:
            arr = preds_by_seed[s]
            p = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64)[mask]
            buy = np.asarray(arr[:, 1], dtype=np.float64)[mask] if (arr.ndim == 2 and arr.shape[1] >= 2) else None
            info, per = evaluate(sub, p, buy)
            info["AUC"] = float(roc_auc_score(sub["is_clicked"], p)) if sub["is_clicked"].nunique() > 1 else None
            info["saturation"] = float(saturation(p))
            sinfos.append(info)
            spers.append(per)
        summary = {"rows": int(sinfos[0]["rows"]), "mixed": int(sinfos[0]["mixed"])}
        for k in ("GAUC", "AUC", "NDCG10", "MRR10", "CTCVR_GAUC", "ECE", "LogLoss", "saturation"):
            vals = [x[k] for x in sinfos if x.get(k) is not None]
            if vals:
                summary[f"{k}_mean"] = float(np.mean(vals))
                summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        metrics[pname] = summary
        pers[pname] = pd.concat(spers).groupby(level=0).mean()
    return metrics, pers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default=str(DEFAULT_P34))
    parser.add_argument("--aligned-dir", default=str(DEFAULT_ALIGNED))
    parser.add_argument("--out-dir", default="runs/phase7_supplement")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    p34_dir = Path(args.p34_dir)
    aligned_dir = Path(args.aligned_dir)
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]

    encoded, joined, counts = load_r3_data(p34_dir, out_dir, smoke=args.smoke)
    print(f"[CrossArch-R3] Loaded R3 data: train={counts[-1]:,}, sp={len(SP)}, dn={len(DN)}", flush=True)

    models_to_run = ["DCNv2_R3", "ESMM_R3"]
    for m in models_to_run:
        for seed in seeds:
            mdir = out_dir / "cross_arch" / f"{m}-{seed}"
            if args.resume and (mdir / "pred.npy").exists() and (mdir / "validation.json").exists():
                print(f"[SKIP] {m}-{seed} already completed.", flush=True)
                continue
            train_one(m, seed, encoded, out_dir, args.batch_size, args.epochs, args.patience, args.lr, args.smoke, device)

    specs = {
        "DCNv2_R3": lambda s: out_dir / "cross_arch" / f"DCNv2_R3-{s}" / "pred.npy",
        "B9_DCNv2_base": lambda s: aligned_dir / "ranking" / f"B9_DCNv2_base-{s}" / "pred.npy",
        "ESMM_R3": lambda s: out_dir / "cross_arch" / f"ESMM_R3-{s}" / "pred.npy",
        "B10_ESMM_base": lambda s: aligned_dir / "ranking" / f"B10_ESMM_base-{s}" / "pred.npy",
        "D7_PLE_R3_BCE": lambda s: p34_dir / f"D7-{s}" / "pred.npy",
        "D6_PLE_base": lambda s: p34_dir / f"D6-{s}" / "pred.npy",
    }
    eval_res = {}
    for name, fn in specs.items():
        preds = {s: np.load(fn(s)) for s in seeds}
        eval_res[name] = eval_model_preds(joined, preds, seeds)

    if not args.smoke and set(seeds) == set(SEEDS):
        check(abs(eval_res["D6_PLE_base"][0]["union"]["GAUC_mean"] - REGRESSION_D6_UNION) <= REGRESSION_TOL, "D6 reg fail")
        check(abs(eval_res["D7_PLE_R3_BCE"][0]["union"]["GAUC_mean"] - REGRESSION_D7_UNION) <= REGRESSION_TOL, "D7 reg fail")

    reps = 100 if args.smoke else 10000
    boot_res = {}
    for pname in ("union", "exposure", "B4", "Ours"):
        pairs = {
            "DCNv2_R3_minus_Base": (eval_res["DCNv2_R3"][1][pname], eval_res["B9_DCNv2_base"][1][pname]),
            "ESMM_R3_minus_Base": (eval_res["ESMM_R3"][1][pname], eval_res["B10_ESMM_base"][1][pname]),
            "PLE_R3_minus_Base": (eval_res["D7_PLE_R3_BCE"][1][pname], eval_res["D6_PLE_base"][1][pname]),
            "DCNv2_R3_minus_PLE_R3": (eval_res["DCNv2_R3"][1][pname], eval_res["D7_PLE_R3_BCE"][1][pname]),
            "ESMM_R3_minus_PLE_R3": (eval_res["ESMM_R3"][1][pname], eval_res["D7_PLE_R3_BCE"][1][pname]),
        }
        boot_res[pname] = bootstrap(pairs, reps=reps)

    out = {
        "note": "3.46M full-scale cross-architecture R3 Agent feature generalization (Base vs R3 across DCN-V2, ESMM, PLE)",
        "seeds": seeds,
        "smoke": args.smoke,
        "reps": reps,
        "elapsed_sec": round(time.time() - t0, 2),
        "models": {k: v[0] for k, v in eval_res.items()},
        "bootstrap": boot_res,
    }
    save(rep_dir / "cross_arch_r3.json", out)

    lines = [
        "# Phase 7 Stage 4：3.46M 全量跨架构 R3 Agent 特征泛化对照（Base vs R3）",
        "",
        f"> 协议：`3,464,297` 训练曝光、`386,962` 验证曝光、种子 `{seeds}`、`{reps}` 次请求级配对 Bootstrap + Holm 校正。",
        "",
    ]
    for pname, title in (("union", "主池：union（9,960 行 / 588 混合请求）"), ("exposure", "辅池：exposure（118,532 行 / 2,043 混合请求）")):
        lines += [
            f"## {title}",
            "",
            "| 模型 | CTR-GAUC (mean±std) | CTR-AUC | NDCG@10 | CTCVR-GAUC | ECE ↓ | LogLoss ↓ | 饱和率 ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        order = sorted(eval_res.keys(), key=lambda k: -eval_res[k][0][pname]["GAUC_mean"])
        for k in order:
            m = eval_res[k][0][pname]
            ctcvr = f"{m['CTCVR_GAUC_mean']:.5f}" if "CTCVR_GAUC_mean" in m else "—"
            lines.append(
                f"| `{k}` | `{m['GAUC_mean']:.5f}±{m['GAUC_std']:.5f}` | `{m['AUC_mean']:.5f}` | `{m['NDCG10_mean']:.5f}` | `{ctcvr}` | `{m['ECE_mean']:.5f}` | `{m['LogLoss_mean']:.5f}` | `{m['saturation_mean']*100:.2f}%` |"
            )
        lines += ["", "| 配对比较 | ΔGAUC | 95% CI | 原始 p | Holm p |", "| :--- | :---: | :---: | :---: | :---: |"]
        for ck, bd in boot_res[pname].items():
            lines.append(f"| `{ck}` | `{bd['delta']:+.5f}` | `[{bd['ci'][0]:+.5f}, {bd['ci'][1]:+.5f}]` | `{bd['p']:.5f}` | `{bd['holm']:.5f}` |")
        lines.append("")
    (rep_dir / "cross_arch_r3.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[CrossArch-R3] Wrote {rep_dir / 'cross_arch_r3.md'} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
