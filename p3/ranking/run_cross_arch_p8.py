#!/usr/bin/env python3
"""Phase 8 Stage 1 (P1): 3.46M full-scale cross-architecture R3 completion.

Completes the 4-architecture Base vs R3 matrix (PLE / DCN-V2 / DIN / ESMM) and
isolates why ESMM_R3 caused CTCVR-GAUC collapse (0.5414 -> 0.4211):
  1. DIN_R3: FuxiCTR DIN with full R3 SP+DN + hist_click_seq (max_len=20, shared target_item_id emb)
     reusing exact frozen cache runs/aligned_eval/cache/hist_click_{train,val,test}_full.npy.
  2. ESMM_R3_decoupled: DecoupledMixedESMM with shared Base embeddings and identical [256,128,64]
     dual towers (p_ctcvr = p_ctr * p_cvr), EXCEPT tower_ctr receives full R3 features (SP+DN)
     while tower_cvr receives ONLY Base features (BASE_SP + BASE_DN).
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

from paired_metrics import S, bootstrap, check, evaluate
from prepare_collab_features import BASE_DENSE_COLS, BASE_SPARSE_COLS
from robust_features import saturation
from robust_queue import read
from scale_data import DN, SP, Y, encode, frame as build_frame
from unified_rerank import CFG, D, F, K, audit, load_split, pools, save

SEEDS = [42, 2026, 3407, 1234, 5678]
SEQ_LEN = 20
DEFAULT_P34 = Path("runs/phase3_4/full-v1")
DEFAULT_ALIGNED = Path("runs/aligned_eval")
DEFAULT_P7 = Path("runs/phase7_supplement")
REGRESSION_D6_UNION = 0.54821
REGRESSION_D7_UNION = 0.56640
REGRESSION_TOL = 1e-5


class DecoupledMixedESMM(torch.nn.Module):
    """ESMM where CTR tower sees full R3 features and CVR tower sees ONLY Base features."""

    def __init__(self, all_features, base_names: List[str]):
        super().__init__()
        from torch_rechub.basic.layers import MLP, EmbeddingLayer

        self.all_features = all_features
        self.base_features = [f for f in all_features if f.name in base_names]
        self.embedding = EmbeddingLayer(all_features)
        width_ctr = sum(f.embed_dim for f in all_features)
        width_cvr = sum(f.embed_dim for f in self.base_features)
        self.tower_ctr = MLP(width_ctr, dims=[256, 128, 64], dropout=0.1)
        self.tower_cvr = MLP(width_cvr, dims=[256, 128, 64], dropout=0.1)

    def forward(self, x):
        ctr_in = self.embedding(x, self.all_features, squeeze_dim=True)
        cvr_in = self.embedding(x, self.base_features, squeeze_dim=True)
        ctr = torch.sigmoid(self.tower_ctr(ctr_in))
        cvr = torch.sigmoid(self.tower_cvr(cvr_in))
        return torch.cat((ctr, ctr * cvr), dim=1)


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


def load_hist_click_cache(
    aligned_dir: Path,
    encoded,
    smoke: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    frames, sizes, _, _ = encoded
    cache_dir = aligned_dir / "cache"
    paths = [cache_dir / f"hist_click_{s}_full.npy" for s in ("train", "val", "test")]
    for p in paths:
        check(p.exists(), f"Missing frozen hist_click cache: {p}")
    tr_h, va_h, te_h = [np.load(p) for p in paths]
    if smoke:
        tr_h = tr_h[: len(frames[0])]
        va_h = va_h[: len(frames[1])]
        te_h = te_h[: len(frames[2])]
    check(tr_h.shape == (len(frames[0]), SEQ_LEN), f"hist train shape {tr_h.shape} != {(len(frames[0]), SEQ_LEN)}")
    check(va_h.shape == (len(frames[1]), SEQ_LEN), f"hist val shape {va_h.shape} != {(len(frames[1]), SEQ_LEN)}")
    check(te_h.shape == (len(frames[2]), SEQ_LEN), f"hist test shape {te_h.shape} != {(len(frames[2]), SEQ_LEN)}")
    max_id = int(sizes["target_item_id"]) - 1
    if smoke:
        tr_h = np.where(tr_h <= max_id, tr_h, 0)
        va_h = np.where(va_h <= max_id, va_h, 0)
        te_h = np.where(te_h <= max_id, te_h, 0)
    else:
        check(int(tr_h.max()) <= max_id, f"hist train max {tr_h.max()} > vocab {max_id}")
        check(int(va_h.max()) <= max_id, f"hist val max {va_h.max()} > vocab {max_id}")
        check(int(te_h.max()) <= max_id, f"hist test max {te_h.max()} > vocab {max_id}")
    return tr_h, va_h, te_h


def make_din_r3(sizes: Dict[str, int], ckpt_dir: Path, emb_dim: int, lr: float, seed: int, device):
    ext_dir = Path(CFG["paths"]["external_dir"])
    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DIN/src"))
    from fuxictr.features import FeatureMap
    from DIN import DIN

    fmap = FeatureMap(dataset_id="aligned_DIN_R3", data_dir=str(ckpt_dir))
    fmap.features = {}
    for col in SP:
        spec = {"source": "", "type": "categorical", "vocab_size": int(sizes[col]), "padding_idx": 0}
        if col == "target_item_id":
            spec["share_embedding"] = "target_item_id"
        fmap.features[col] = spec
    fmap.features["hist_click_seq"] = {
        "source": "",
        "type": "sequence",
        "vocab_size": int(sizes["target_item_id"]),
        "padding_idx": 0,
        "max_len": SEQ_LEN,
        "share_embedding": "target_item_id",
    }
    for col in DN:
        fmap.features[col] = {"source": "", "type": "numeric"}
    fmap.labels = ["is_clicked"]
    fmap.set_column_index()
    fmap.default_emb_dim = emb_dim

    torch.manual_seed(seed)
    model = DIN(
        feature_map=fmap,
        model_id=f"DIN_R3_{seed}",
        gpu=0 if device.type == "cuda" else -1,
        dnn_hidden_units=[256, 128, 64],
        dnn_activations="ReLU",
        attention_hidden_units=[64, 32],
        attention_activations="Dice",
        din_target_field=[("target_item_id",)],
        din_sequence_field=[("hist_click_seq",)],
        din_use_softmax=False,
        learning_rate=lr,
        embedding_dim=emb_dim,
        net_dropout=0.1,
        batch_norm=True,
        verbose=0,
        model_root=str(ckpt_dir / f"_fuxi_DIN_R3_{seed}"),
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    )
    return model.to(device)


def make_esmm_r3_decoupled(sizes: Dict[str, int], emb_dim: int, seed: int, device):
    from torch_rechub.basic.features import DenseFeature, SparseFeature

    torch.manual_seed(seed)
    all_feats = [SparseFeature(c, vocab_size=int(sizes[c]), embed_dim=emb_dim) for c in SP] + [
        DenseFeature(c) for c in DN
    ]
    base_names = BASE_SPARSE_COLS + BASE_DENSE_COLS
    return DecoupledMixedESMM(all_feats, base_names).to(device)


def train_one(
    model_name: str,
    seed: int,
    encoded,
    hist_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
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

    model_dir = out_dir / "cross_arch_p8" / f"{model_name}-{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    emb_dim = int(CFG["ranking"]["embed_dim"])
    is_esmm = model_name == "ESMM_R3_decoupled"
    is_din = model_name == "DIN_R3"

    if is_esmm:
        model = make_esmm_r3_decoupled(sizes, emb_dim, seed, device)
    else:
        model = make_din_r3(sizes, model_dir, emb_dim, lr, seed, device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCELoss()

    def build_batch(split_i: int, ix):
        sb = torch.from_numpy(sp_all[split_i][ix]).long().to(device, non_blocking=True)
        db = torch.from_numpy(dn_all[split_i][ix]).float().to(device, non_blocking=True)
        d = {c: sb[:, j] for j, c in enumerate(SP)}
        d.update({c: db[:, j] for j, c in enumerate(DN)})
        if is_din and hist_arrays is not None:
            d["hist_click_seq"] = torch.from_numpy(hist_arrays[split_i][ix]).long().to(device, non_blocking=True)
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
        ctcvr_str = f" val_CTCVR_GAUC={va_info.get('CTCVR_GAUC')}" if is_esmm else ""
        print(
            f"[{model_name} seed={seed} ep={ep}/{max_epochs}] val_AUC={va_auc:.5f} val_GAUC={va_gauc:.5f} "
            f"val_LL={va_ll:.5f} sat={va_sat:.4f}{ctcvr_str}",
            flush=True,
        )
        if va_gauc > best_score:
            best_score = va_gauc
            best_epoch = ep
            best_val_info = {
                "epoch": ep,
                "val_auc": va_auc,
                "val_gauc": va_gauc,
                "val_ctcvr_gauc": float(va_info["CTCVR_GAUC"]) if (is_esmm and va_info.get("CTCVR_GAUC") is not None) else None,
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
    best_val_info["peak_mib"] = round(float(torch.cuda.max_memory_allocated() / 2**20), 2) if device.type == "cuda" else 0.0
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
        agg = {
            "rows": int(sinfos[0]["rows"]),
            "mixed": int(sinfos[0]["mixed"]),
            "GAUC_mean": float(np.mean([x["GAUC"] for x in sinfos])),
            "GAUC_std": float(np.std([x["GAUC"] for x in sinfos], ddof=0)) if len(sinfos) > 1 else 0.0,
            "AUC_mean": float(np.mean([x["AUC"] for x in sinfos if x["AUC"] is not None])),
            "NDCG5_mean": float(np.mean([x["NDCG5"] for x in sinfos])),
            "NDCG10_mean": float(np.mean([x["NDCG10"] for x in sinfos])),
            "MRR10_mean": float(np.mean([x["MRR10"] for x in sinfos])),
            "ECE_mean": float(np.mean([x["ECE"] for x in sinfos])),
            "LogLoss_mean": float(np.mean([x["LogLoss"] for x in sinfos])),
            "saturation_mean": float(np.mean([x["saturation"] for x in sinfos])),
        }
        if "CTCVR_GAUC" in sinfos[0] and sinfos[0]["CTCVR_GAUC"] is not None:
            agg["CTCVR_GAUC_mean"] = float(np.mean([x["CTCVR_GAUC"] for x in sinfos]))
            agg["CTCVR_GAUC_std"] = float(np.std([x["CTCVR_GAUC"] for x in sinfos], ddof=0)) if len(sinfos) > 1 else 0.0
        metrics[pname] = agg

        base_per = spers[0].copy()
        base_per["auc"] = pd.concat([x["auc"] for x in spers], axis=1).mean(axis=1)
        pers[pname] = base_per
    return metrics, pers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default=str(DEFAULT_P34))
    parser.add_argument("--aligned-dir", default=str(DEFAULT_ALIGNED))
    parser.add_argument("--p7-dir", default=str(DEFAULT_P7))
    parser.add_argument("--out-dir", default="runs/phase8_supplement")
    parser.add_argument("--models", default="DIN_R3,ESMM_R3_decoupled")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    p34_dir = Path(args.p34_dir)
    aligned_dir = Path(args.aligned_dir)
    p7_dir = Path(args.p7_dir)
    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    seeds = SEEDS[:1] if args.smoke else SEEDS

    encoded, joined, _ = load_r3_data(p34_dir, out_dir, args.smoke)
    hist_arrays = load_hist_click_cache(aligned_dir, encoded, args.smoke) if "DIN_R3" in models else None

    if not args.eval_only:
        for m in models:
            for seed in seeds:
                pred_p = out_dir / "cross_arch_p8" / f"{m}-{seed}" / "pred.npy"
                if args.resume and pred_p.exists():
                    print(f"[SKIP] {m}-{seed} exists", flush=True)
                    continue
                train_one(m, seed, encoded, hist_arrays, out_dir, args.batch_size, args.epochs, args.patience, args.lr, args.smoke, device)

    specs = {
        "DIN_R3": lambda s: out_dir / "cross_arch_p8" / f"DIN_R3-{s}" / "pred.npy",
        "B8_DIN_base": lambda s: aligned_dir / "ranking" / f"B8_DIN_base-{s}" / "pred.npy",
        "ESMM_R3_decoupled": lambda s: out_dir / "cross_arch_p8" / f"ESMM_R3_decoupled-{s}" / "pred.npy",
        "ESMM_R3": lambda s: p7_dir / "cross_arch" / f"ESMM_R3-{s}" / "pred.npy",
        "B10_ESMM_base": lambda s: aligned_dir / "ranking" / f"B10_ESMM_base-{s}" / "pred.npy",
        "DCNv2_R3": lambda s: p7_dir / "cross_arch" / f"DCNv2_R3-{s}" / "pred.npy",
        "B9_DCNv2_base": lambda s: aligned_dir / "ranking" / f"B9_DCNv2_base-{s}" / "pred.npy",
        "D7_PLE_R3_BCE": lambda s: p34_dir / f"D7-{s}" / "pred.npy",
        "D6_PLE_base": lambda s: p34_dir / f"D6-{s}" / "pred.npy",
    }
    eval_res = {}
    for name, fn in specs.items():
        if not all(fn(s).exists() for s in seeds):
            print(f"[WARN] Skipping {name} (missing pred.npy for seeds={seeds})", flush=True)
            continue
        preds = {s: np.load(fn(s)) for s in seeds}
        eval_res[name] = eval_model_preds(joined, preds, seeds)

    if not args.smoke and set(seeds) == set(SEEDS):
        if "D6_PLE_base" in eval_res:
            check(abs(eval_res["D6_PLE_base"][0]["union"]["GAUC_mean"] - REGRESSION_D6_UNION) <= REGRESSION_TOL, "D6 reg fail")
        if "D7_PLE_R3_BCE" in eval_res:
            check(abs(eval_res["D7_PLE_R3_BCE"][0]["union"]["GAUC_mean"] - REGRESSION_D7_UNION) <= REGRESSION_TOL, "D7 reg fail")

    reps = 100 if args.smoke else 10000
    boot_res = {}
    for pname in ("union", "exposure", "B4", "Ours"):
        cand_pairs = {
            "DIN_R3_minus_Base": ("DIN_R3", "B8_DIN_base"),
            "DIN_R3_minus_PLE_R3": ("DIN_R3", "D7_PLE_R3_BCE"),
            "ESMM_decoupled_minus_Base": ("ESMM_R3_decoupled", "B10_ESMM_base"),
            "ESMM_decoupled_minus_ESMM_R3": ("ESMM_R3_decoupled", "ESMM_R3"),
            "ESMM_decoupled_minus_PLE_R3": ("ESMM_R3_decoupled", "D7_PLE_R3_BCE"),
            "DCNv2_R3_minus_Base": ("DCNv2_R3", "B9_DCNv2_base"),
            "ESMM_R3_minus_Base": ("ESMM_R3", "B10_ESMM_base"),
            "PLE_R3_minus_Base": ("D7_PLE_R3_BCE", "D6_PLE_base"),
        }
        pairs = {
            ck: (eval_res[a][1][pname], eval_res[b][1][pname])
            for ck, (a, b) in cand_pairs.items()
            if a in eval_res and b in eval_res
        }
        if pairs:
            boot_res[pname] = bootstrap(pairs, reps=reps)

    out = {
        "note": "Phase 8 3.46M 4-architecture Base vs R3 completion + ESMM tower-decoupled ablation",
        "seeds": seeds,
        "smoke": args.smoke,
        "reps": reps,
        "elapsed_sec": round(time.time() - t0, 2),
        "models": {k: v[0] for k, v in eval_res.items()},
        "bootstrap": boot_res,
    }
    save(rep_dir / "cross_arch_p8.json", out)

    lines = [
        "# Phase 8 P1：3.46M 全量四架构 Base vs R3 闭环与 ESMM 塔间解耦消融",
        "",
        f"> 协议：`3,464,297` 训练曝光、`386,962` 验证曝光、种子 `{seeds}`、`{reps}` 次请求级配对 Bootstrap + Holm 校正。",
        "",
    ]
    for pname, title in (("union", "主池：union（9,960 行 / 588 混合请求）"), ("exposure", "辅池：exposure（118,532 行 / 2,043 混合请求）")):
        lines += [
            f"## {title}",
            "",
            "| 模型 | CTR-GAUC (mean±std) | CTR-AUC | NDCG@5 | NDCG@10 | MRR@10 | CTCVR-GAUC | ECE ↓ | LogLoss ↓ | 饱和率 ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        order = sorted(eval_res.keys(), key=lambda k: -eval_res[k][0][pname]["GAUC_mean"])
        for k in order:
            m = eval_res[k][0][pname]
            ctcvr = f"{m['CTCVR_GAUC_mean']:.5f}" if "CTCVR_GAUC_mean" in m else "—"
            lines.append(
                f"| `{k}` | `{m['GAUC_mean']:.5f}±{m['GAUC_std']:.5f}` | `{m['AUC_mean']:.5f}` | `{m['NDCG5_mean']:.5f}` | "
                f"`{m['NDCG10_mean']:.5f}` | `{m['MRR10_mean']:.5f}` | `{ctcvr}` | `{m['ECE_mean']:.5f}` | "
                f"`{m['LogLoss_mean']:.5f}` | `{m['saturation_mean']*100:.2f}%` |"
            )
        lines += ["", "| 配对比较 | ΔGAUC | 95% CI | 原始 p | Holm p |", "| :--- | :---: | :---: | :---: | :---: |"]
        for ck, bd in boot_res.get(pname, {}).items():
            lines.append(f"| `{ck}` | `{bd['delta']:+.5f}` | `[{bd['ci'][0]:+.5f}, {bd['ci'][1]:+.5f}]` | `{bd['p']:.5f}` | `{bd['holm']:.5f}` |")
        lines.append("")
    (rep_dir / "cross_arch_p8.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[CrossArch-P8] Wrote {rep_dir / 'cross_arch_p8.md'} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
