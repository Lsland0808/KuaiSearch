#!/usr/bin/env python3
"""Phase 1 Step 7A (B8 DIN & B9 DCN-V2): Full KuaiSearch-Lite CTR Ranking Baselines via FuxiCTR."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

from metrics import evaluate_binary_predictions, evaluate_by_slices


def load_split(feat_dir: Path, split: str):
    d = feat_dir / split
    data = {
        "sparse": np.load(d / "sparse.npy"),
        "dense": np.load(d / "dense.npy"),
        "hist_click": np.load(d / "hist_click.npy"),
        "y_click": np.load(d / "y_click.npy"),
        "session_id": np.load(d / "session_id.npy"),
    }
    if split == "test":
        data["is_agent_subset"] = np.load(d / "is_agent_subset.npy")
        data["slices"] = {
            scol: np.load(d / f"slice_{scol}.npy")
            for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]
        }
    return data


def make_batch_dict(sparse_b, dense_b, hist_b, sparse_cols, dense_cols, include_seq: bool, device):
    bd = {}
    for i, col in enumerate(sparse_cols):
        bd[col] = torch.from_numpy(sparse_b[:, i]).long().to(device, non_blocking=True)
    for i, col in enumerate(dense_cols):
        bd[col] = torch.from_numpy(dense_b[:, i]).float().to(device, non_blocking=True)
    if include_seq:
        bd["hist_click_seq"] = torch.from_numpy(hist_b).long().to(device, non_blocking=True)
    return bd


def predict_all(model, split_data, sparse_cols, dense_cols, include_seq: bool, batch_size: int, device):
    model.eval()
    n = len(split_data["y_click"])
    preds = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bd = make_batch_dict(
                split_data["sparse"][s:e],
                split_data["dense"][s:e],
                split_data["hist_click"][s:e],
                sparse_cols,
                dense_cols,
                include_seq,
                device,
            )
            preds[s:e] = model(bd)["y_pred"].squeeze(-1).float().cpu().numpy()
    return preds


def train_and_eval_model(model_name: str, cfg: dict, meta: dict, tr, va, te, device):
    t0 = time.time()
    ext_dir = Path(cfg["paths"]["external_dir"])
    ckpt_dir = Path(cfg["ranking"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    from fuxictr.features import FeatureMap

    sparse_cols = meta["sparse_cols"]
    dense_cols = meta["dense_cols"]
    vsz = meta["vocab_sizes"]
    emb_dim = int(cfg["ranking"]["embed_dim"])
    seq_len = int(meta["seq_len_click"])
    include_seq = (model_name == "DIN")

    fmap = FeatureMap(dataset_id="kuaisearch_lite", data_dir=str(ckpt_dir))
    fmap.features = {}
    for col in sparse_cols:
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
    for col in dense_cols:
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
        model_root=str(ckpt_dir / f"_fuxi_{model_name}"),
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    )

    if model_name == "DIN":
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DIN/src"))
        from DIN import DIN
        model = DIN(
            model_id="B8_DIN",
            dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            attention_hidden_units=[64, 32],
            attention_activations="Dice",
            din_target_field=[("target_item_id",)],
            din_sequence_field=[("hist_click_seq",)],
            din_use_softmax=False,
            **common_kw,
        ).to(device)
    elif model_name == "DCNv2":
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DCNv2/src"))
        from DCNv2 import DCNv2
        model = DCNv2(
            model_id="B9_DCNv2",
            model_structure="parallel",
            parallel_dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            num_cross_layers=3,
            **common_kw,
        ).to(device)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    bs = int(cfg["ranking"]["batch_size"])
    epochs = int(cfg["ranking"]["epochs"])
    patience = int(cfg["ranking"]["patience"])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["ranking"]["lr"]))
    bce = torch.nn.BCELoss()

    n_tr = len(tr["y_click"])
    rng = np.random.default_rng(int(cfg["seed"]))
    best_auc = -1.0
    best_path = ckpt_dir / f"{model_name.lower()}_best.pt"
    no_imp = 0

    print(f"[{model_name}] Training on {n_tr:,} exposures (bs={bs}, max_ep={epochs}, device={device})...", flush=True)
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        perm = rng.permutation(n_tr)
        model.train()
        loss_sum, steps = 0.0, 0
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            bd = make_batch_dict(
                tr["sparse"][idx], tr["dense"][idx], tr["hist_click"][idx],
                sparse_cols, dense_cols, include_seq, device,
            )
            y = torch.from_numpy(tr["y_click"][idx]).float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = torch.clamp(model(bd)["y_pred"].squeeze(-1), 1e-6, 1.0 - 1e-6)
            loss = bce(pred, y)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            steps += 1

        va_preds = predict_all(model, va, sparse_cols, dense_cols, include_seq, bs * 2, device)
        va_auc = float(roc_auc_score(va["y_click"], va_preds))
        print(f"  [{model_name} Ep {ep}/{epochs}] train_loss={loss_sum/steps:.4f} | val_auc={va_auc:.5f} | {time.time()-t_ep:.1f}s", flush=True)
        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            no_imp = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"  [{model_name}] Early stopping at epoch {ep} (best val_auc={best_auc:.5f})", flush=True)
                break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    te_preds = predict_all(model, te, sparse_cols, dense_cols, include_seq, bs * 2, device)

    full_m = evaluate_binary_predictions(te["y_click"], te_preds, te["session_id"])
    sub_mask = te["is_agent_subset"] == 1
    sub_m = evaluate_binary_predictions(te["y_click"][sub_mask], te_preds[sub_mask], te["session_id"][sub_mask])
    slice_m = evaluate_by_slices(te["y_click"], te_preds, te["session_id"], te["slices"])

    tag = "b8_din" if model_name == "DIN" else "b9_dcnv2"
    out = {
        "method": f"{'B8_DIN' if model_name == 'DIN' else 'B9_DCNv2'}_FuxiCTR",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_auc": best_auc,
        "full_test_ctr": full_m,
        "agent_subset_test_ctr": sub_m,
        "by_slices_ctr": slice_m,
    }
    with open(rep_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] TEST -> Full AUC={full_m['AUC']:.4f}, GAUC={full_m['GAUC']:.4f}, ECE={full_m['ECE']:.5f} | "
          f"AgentSub AUC={sub_m['AUC']:.4f}, GAUC={sub_m['GAUC']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    feat_dir = Path(cfg["ranking"]["features_dir"])
    with open(feat_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("[Step 7A] Loading rank feature splits into RAM...", flush=True)
    tr = load_split(feat_dir, "train")
    va = load_split(feat_dir, "val")
    te = load_split(feat_dir, "test")

    train_and_eval_model("DIN", cfg, meta, tr, va, te, device)
    train_and_eval_model("DCNv2", cfg, meta, tr, va, te, device)


if __name__ == "__main__":
    main()
