#!/usr/bin/env python3
"""Phase 3 Step 2: Train & evaluate Tier 3 (no Agent features), Tier 4 (full Agent features), and 3 Feature Ablations on DIN, DCN-V2, PLE."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.models.multi_task import PLE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/agent"))

from eval_tier2_llm_rank import compute_ndcg_at_k
from metrics import evaluate_binary_predictions


def load_split(feat_dir: Path, split: str):
    d = feat_dir / split
    return {
        "sparse": np.load(d / "sparse.npy"),
        "dense": np.load(d / "dense.npy"),
        "hist_click": np.load(d / "hist_click.npy"),
        "y_click": np.load(d / "y_click.npy"),
        "y_buy": np.load(d / "y_buy.npy"),
        "session_id": np.load(d / "session_id.npy"),
    }


def select_columns(meta: Dict, variant: str):
    """Return active (sparse_cols, sparse_idxs, dense_cols, dense_idxs) for a Tier/Ablation variant."""
    all_sp = meta["all_sparse_cols"]
    all_dn = meta["all_dense_cols"]
    base_sp = list(meta["base_sparse_cols"])
    base_dn = list(meta["base_dense_cols"])

    if variant == "tier3":
        sp_cols, dn_cols = base_sp, base_dn
    elif variant == "tier4_full":
        sp_cols, dn_cols = list(all_sp), list(all_dn)
    elif variant.startswith("tier4_wo_"):
        drop_grp = variant.replace("tier4_wo_", "")
        drop_sp = set(meta["agent_groups"][drop_grp]["sparse"])
        drop_dn = set(meta["agent_groups"][drop_grp]["dense"])
        sp_cols = [c for c in all_sp if c not in drop_sp]
        dn_cols = [c for c in all_dn if c not in drop_dn]
    else:
        raise ValueError(f"Unknown variant: {variant}")

    sp_cols = [c for c in sp_cols if c not in meta.get("exclude", ())]
    dn_cols = [c for c in dn_cols if c not in meta.get("exclude", ())]
    sp_idx = [all_sp.index(c) for c in sp_cols]
    dn_idx = [all_dn.index(c) for c in dn_cols]
    return sp_cols, sp_idx, dn_cols, dn_idx


def run_fuxictr_variant(
    model_name: str,
    variant: str,
    cfg: Dict,
    meta: Dict,
    tr,
    va,
    te,
    device: torch.device,
    epochs_override: int = 0,
    replay_path=None,
    benchmark=None,
    epoch_data=None,
    capture=None,
):
    t0 = time.time()
    ext_dir = Path(cfg["paths"]["external_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    pred_dir = Path(cfg["paths"]["collab_pred_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    from fuxictr.features import FeatureMap

    sp_cols, sp_idx, dn_cols, dn_idx = select_columns(meta, variant)
    vsz = meta["vocab_sizes"]
    emb_dim = int(cfg["ranking"]["embed_dim"])
    seq_len = int(meta["seq_len_click"])
    include_seq = (model_name == "DIN")

    fmap = FeatureMap(dataset_id=f"p3_{model_name}_{variant}", data_dir=str(ckpt_dir))
    fmap.features = {}
    for col in sp_cols:
        spec = {"source": "", "type": "categorical", "vocab_size": int(vsz[col]), "padding_idx": 0}
        if include_seq and col == "target_item_id":
            spec["share_embedding"] = "target_item_id"
        fmap.features[col] = spec
    if include_seq:
        fmap.features["hist_click_seq"] = {
            "source": "",
            "type": "sequence",
            "vocab_size": int(vsz["target_item_id"]),
            "padding_idx": 0,
            "max_len": seq_len,
            "share_embedding": "target_item_id",
        }
    for col in dn_cols:
        fmap.features[col] = {"source": "", "type": "numeric"}
    fmap.labels = ["is_clicked"]
    fmap.set_column_index()
    fmap.default_emb_dim = emb_dim

    common_kw = dict(
        feature_map=fmap,
        gpu=0 if torch.cuda.is_available() else -1,
        learning_rate=float(cfg["ranking"]["lr"]),
        embedding_dim=emb_dim,
        net_dropout=0.1,
        batch_norm=True,
        verbose=0,
        model_root=str(ckpt_dir / f"_fuxi_{model_name}_{variant}"),
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    )

    torch.manual_seed(int(cfg["seed"]))
    if model_name == "DIN":
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DIN/src"))
        from DIN import DIN
        model = DIN(
            model_id=f"{model_name}_{variant}",
            dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            attention_hidden_units=[64, 32],
            attention_activations="Dice",
            din_target_field=[("target_item_id",)],
            din_sequence_field=[("hist_click_seq",)],
            din_use_softmax=False,
            **common_kw,
        ).to(device)
    else:
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DCNv2/src"))
        from DCNv2 import DCNv2
        model = DCNv2(
            model_id=f"{model_name}_{variant}",
            model_structure="parallel",
            parallel_dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            num_cross_layers=3,
            **common_kw,
        ).to(device)

    def make_bd(split_d, idx_slice):
        bd = {}
        sp_sub = split_d["sparse"][idx_slice]
        dn_sub = split_d["dense"][idx_slice]
        for j, col in zip(sp_idx, sp_cols):
            bd[col] = torch.from_numpy(sp_sub[:, j]).long().to(device, non_blocking=True)
        for j, col in zip(dn_idx, dn_cols):
            bd[col] = torch.from_numpy(dn_sub[:, j]).float().to(device, non_blocking=True)
        if include_seq:
            bd["hist_click_seq"] = torch.from_numpy(split_d["hist_click"][idx_slice]).long().to(device, non_blocking=True)
        return bd

    def predict(split_d, bs_eval):
        model.eval()
        n = len(split_d["y_click"])
        out = np.empty(n, dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, n, bs_eval):
                e = min(s + bs_eval, n)
                bd = make_bd(split_d, slice(s, e))
                out[s:e] = torch.clamp(model(bd)["y_pred"].squeeze(-1), 1e-6, 1.0 - 1e-6).float().cpu().numpy()
        return out

    bs = int(cfg["ranking"]["batch_size"])
    epochs = epochs_override if epochs_override > 0 else int(cfg["ranking"]["epochs"])
    patience = int(cfg["ranking"]["patience"])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["ranking"]["lr"]))
    bce = torch.nn.BCELoss()
    rng = np.random.default_rng(int(cfg["seed"]))

    best_auc, no_imp = -1.0, 0
    best_path = ckpt_dir / f"{model_name.lower()}_{variant}_best.pt"
    n_tr = len(tr["y_click"])

    if replay_path is not None:
        best_path, epochs = replay_path, 0
    for ep in range(1, epochs + 1):
        if epoch_data is not None:
            tr = epoch_data(ep)
        perm = rng.permutation(n_tr)
        model.train()
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            bd = make_bd(tr, idx)
            y = torch.from_numpy(tr["y_click"][idx]).float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = torch.clamp(model(bd)["y_pred"].squeeze(-1), 1e-6, 1.0 - 1e-6)
            loss = bce(pred, y)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            opt.step()
        va_p = predict(va, bs * 2)
        va_auc = float(roc_auc_score(va["y_click"], va_p)) if len(np.unique(va["y_click"])) > 1 else 0.5
        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            no_imp = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    if capture is not None:
        return capture(predict)
    if benchmark is not None:
        benchmark(predict, te)
    t_inf = time.time()
    te_p = predict(te, bs * 2)
    inf_ms_per_sess = (time.time() - t_inf) * 1000.0 / max(len(np.unique(te["session_id"])), 1)
    np.save(pred_dir / f"{model_name.lower()}_{variant}_ctr.npy", te_p)

    m = evaluate_binary_predictions(te["y_click"], te_p, te["session_id"])
    m["NDCG@10"] = compute_ndcg_at_k(te["y_click"], te_p, te["session_id"], k=10)
    m["best_val_auc"] = round(best_auc, 5)
    m["inf_ms_per_session"] = round(inf_ms_per_sess, 3)
    m["elapsed_sec"] = round(time.time() - t0, 2)
    print(
        f"[{model_name} | {variant}] CTR-AUC={m['AUC']:.4f}, GAUC={m['GAUC']:.4f}, "
        f"NDCG@10={m['NDCG@10']:.4f}, ECE={m['ECE']:.5f} ({m['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return m


def run_ple_variant(
    variant: str,
    cfg: Dict,
    meta: Dict,
    tr,
    va,
    te,
    device: torch.device,
    epochs_override: int = 0,
    replay_path=None,
    benchmark=None,
    epoch_data=None,
    capture=None,
):
    t0 = time.time()
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    pred_dir = Path(cfg["paths"]["collab_pred_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    sp_cols, sp_idx, dn_cols, dn_idx = select_columns(meta, variant)
    vsz = meta["vocab_sizes"]
    emb_dim = int(cfg["ranking"]["embed_dim"])

    feats = [SparseFeature(c, vocab_size=int(vsz[c]), embed_dim=emb_dim) for c in sp_cols] + [
        DenseFeature(c) for c in dn_cols
    ]

    torch.manual_seed(int(cfg["seed"]))
    model = PLE(
        features=feats,
        task_types=["classification", "classification"],
        n_level=2,
        n_expert_specific=2,
        n_expert_shared=2,
        expert_params={"dims": [128, 64], "dropout": 0.1},
        tower_params_list=[{"dims": [64, 32], "dropout": 0.1}, {"dims": [64, 32], "dropout": 0.1}],
    ).to(device)

    def make_xd(split_d, idx_slice):
        xd = {}
        sp_sub = split_d["sparse"][idx_slice]
        dn_sub = split_d["dense"][idx_slice]
        for j, col in zip(sp_idx, sp_cols):
            xd[col] = torch.from_numpy(sp_sub[:, j]).long().to(device, non_blocking=True)
        for j, col in zip(dn_idx, dn_cols):
            xd[col] = torch.from_numpy(dn_sub[:, j]).float().to(device, non_blocking=True)
        return xd

    def predict(split_d, bs_eval):
        model.eval()
        n = len(split_d["y_click"])
        pc = np.empty(n, dtype=np.float32)
        pb = np.empty(n, dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, n, bs_eval):
                e = min(s + bs_eval, n)
                out = model(make_xd(split_d, slice(s, e))).float().cpu().numpy()
                pc[s:e] = np.clip(out[:, 0], 1e-6, 1.0 - 1e-6)
                pb[s:e] = np.clip(out[:, 1], 1e-6, 1.0 - 1e-6)
        return pc, pb

    bs = int(cfg["ranking"]["batch_size"])
    epochs = epochs_override if epochs_override > 0 else int(cfg["ranking"]["epochs"])
    patience = int(cfg["ranking"]["patience"])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["ranking"]["lr"]))
    bce = torch.nn.BCELoss()
    rng = np.random.default_rng(int(cfg["seed"]))

    best_score, no_imp = -1.0, 0
    best_path = ckpt_dir / f"ple_{variant}_best.pt"
    n_tr = len(tr["y_click"])

    if replay_path is not None:
        best_path, epochs = replay_path, 0
    for ep in range(1, epochs + 1):
        if epoch_data is not None:
            tr = epoch_data(ep)
        perm = rng.permutation(n_tr)
        model.train()
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xd = make_xd(tr, idx)
            yc = torch.from_numpy(tr["y_click"][idx]).float().to(device, non_blocking=True)
            yb = torch.from_numpy(tr["y_buy"][idx]).float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xd)
            loss = bce(torch.clamp(out[:, 0], 1e-6, 1.0 - 1e-6), yc) + bce(
                torch.clamp(out[:, 1], 1e-6, 1.0 - 1e-6), yb
            )
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            opt.step()
        va_c, va_b = predict(va, bs * 2)
        auc_c = float(roc_auc_score(va["y_click"], va_c)) if len(np.unique(va["y_click"])) > 1 else 0.5
        auc_b = float(roc_auc_score(va["y_buy"], va_b)) if len(np.unique(va["y_buy"])) > 1 else 0.5
        sc = 0.5 * (auc_c + auc_b)
        if sc > best_score + 1e-4:
            best_score = sc
            no_imp = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    if capture is not None:
        return capture(predict)
    if benchmark is not None:
        benchmark(predict, te)
    t_inf = time.time()
    te_c, te_b = predict(te, bs * 2)
    inf_ms_per_sess = (time.time() - t_inf) * 1000.0 / max(len(np.unique(te["session_id"])), 1)
    te_cvr = np.clip(te_b / np.clip(te_c, 1e-4, 1.0), 1e-6, 1.0 - 1e-6)

    np.save(pred_dir / f"ple_{variant}_ctr.npy", te_c)
    np.save(pred_dir / f"ple_{variant}_ctcvr.npy", te_b)
    np.save(pred_dir / f"ple_{variant}_cvr.npy", te_cvr)

    cm = evaluate_binary_predictions(te["y_click"], te_c, te["session_id"])
    cm["NDCG@10"] = compute_ndcg_at_k(te["y_click"], te_c, te["session_id"], k=10)
    bm = evaluate_binary_predictions(te["y_buy"], te_b, te["session_id"])
    bm["NDCG@10"] = compute_ndcg_at_k(te["y_buy"], te_b, te["session_id"], k=10)
    clk = te["y_click"] == 1
    vm = evaluate_binary_predictions(te["y_buy"][clk], te_cvr[clk], te["session_id"][clk])

    res = {
        "ctr": cm,
        "cvr": vm,
        "ctcvr": bm,
        "best_val_avg_auc": round(best_score, 5),
        "inf_ms_per_session": round(inf_ms_per_sess, 3),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"[PLE | {variant}] CTR-AUC={cm['AUC']:.4f}, GAUC={cm['GAUC']:.4f}, "
        f"CVR-AUC={vm['AUC'] if vm['AUC'] is not None else -1:.4f}, "
        f"CTCVR-AUC={bm['AUC'] if bm['AUC'] is not None else -1:.4f}, ECE={cm['ECE']:.5f}",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase3.yaml")
    parser.add_argument("--family", choices=["fuxictr", "ple", "all"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    feat_dir = Path(cfg["paths"]["collab_feat_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    with open(feat_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr = load_split(feat_dir, "train")
    va = load_split(feat_dir, "val")
    te = load_split(feat_dir, "test")
    ep_ov = 2 if args.smoke else 0

    variants_full = ["tier3", "tier4_full", "tier4_wo_budget", "tier4_wo_three_state", "tier4_wo_intent_tags"]

    if args.family in {"fuxictr", "all"}:
        out_fuxi = {"DIN": {}, "DCNv2": {}}
        for v in ["tier3", "tier4_full"]:
            out_fuxi["DIN"][v] = run_fuxictr_variant("DIN", v, cfg, meta, tr, va, te, device, epochs_override=ep_ov)
        for v in variants_full:
            out_fuxi["DCNv2"][v] = run_fuxictr_variant("DCNv2", v, cfg, meta, tr, va, te, device, epochs_override=ep_ov)
        with open(rep_dir / "phase3_fuxictr_collab.json", "w", encoding="utf-8") as f:
            json.dump(out_fuxi, f, ensure_ascii=False, indent=2)

    if args.family in {"ple", "all"}:
        out_ple = {"PLE": {}}
        for v in variants_full:
            out_ple["PLE"][v] = run_ple_variant(v, cfg, meta, tr, va, te, device, epochs_override=ep_ov)
        with open(rep_dir / "phase3_ple_collab.json", "w", encoding="utf-8") as f:
            json.dump(out_ple, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
