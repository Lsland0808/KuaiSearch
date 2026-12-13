#!/usr/bin/env python3
"""Phase 1 Step 7B (B10 ESMM & PLE): Full KuaiSearch-Lite Multi-Task (CTR + CVR + CTCVR) Baselines via torch-rechub."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch_rechub.basic.features import DenseFeature, SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer, MLP
from torch_rechub.models.multi_task import PLE

from metrics import evaluate_binary_predictions, evaluate_by_slices


class MixedESMM(torch.nn.Module):
    """Share mixed features across towers and expose CTR and joint purchase probability."""

    def __init__(self, features):
        super().__init__()
        self.features = features
        self.embedding = EmbeddingLayer(features)
        width = sum(f.embed_dim for f in features)
        self.tower_cvr = MLP(width, dims=[256, 128, 64], dropout=0.1)
        self.tower_ctr = MLP(width, dims=[256, 128, 64], dropout=0.1)

    def forward(self, x):
        # The unsqueezed torch-rechub path omits dense fields.
        inputs = self.embedding(x, self.features, squeeze_dim=True)
        cvr = torch.sigmoid(self.tower_cvr(inputs))
        ctr = torch.sigmoid(self.tower_ctr(inputs))
        return torch.cat((ctr, ctr * cvr), dim=1)


def load_split(feat_dir: Path, split: str):
    d = feat_dir / split
    data = {
        "sparse": np.load(d / "sparse.npy"),
        "dense": np.load(d / "dense.npy"),
        "y_click": np.load(d / "y_click.npy"),
        "y_buy": np.load(d / "y_buy.npy"),
        "session_id": np.load(d / "session_id.npy"),
    }
    if split == "test":
        data["is_agent_subset"] = np.load(d / "is_agent_subset.npy")
        data["slices"] = {
            scol: np.load(d / f"slice_{scol}.npy")
            for scol in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]
        }
    return data


def make_x_dict(sparse_b, dense_b, sparse_cols, dense_cols, device):
    x = {}
    for i, col in enumerate(sparse_cols):
        x[col] = torch.from_numpy(sparse_b[:, i]).long().to(device, non_blocking=True)
    for i, col in enumerate(dense_cols):
        x[col] = torch.from_numpy(dense_b[:, i]).float().to(device, non_blocking=True)
    return x


def predict_all(model, split_data, sparse_cols, dense_cols, batch_size: int, device):
    model.eval()
    n = len(split_data["y_click"])
    p_ctr = np.empty(n, dtype=np.float32)
    p_ctcvr = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            xd = make_x_dict(split_data["sparse"][s:e], split_data["dense"][s:e], sparse_cols, dense_cols, device)
            out = model(xd).float().cpu().numpy()
            p_ctr[s:e] = out[:, 0]
            p_ctcvr[s:e] = out[:, 1]
    return p_ctr, p_ctcvr


def train_and_eval_mt(model_name: str, cfg: dict, meta: dict, tr, va, te, device):
    t0 = time.time()
    ckpt_dir = Path(cfg["ranking"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    sparse_cols = meta["sparse_cols"]
    dense_cols = meta["dense_cols"]
    vsz = meta["vocab_sizes"]
    emb_dim = int(cfg["ranking"]["embed_dim"])

    all_feats = [SparseFeature(col, vocab_size=int(vsz[col]), embed_dim=emb_dim) for col in sparse_cols]
    all_feats.extend(DenseFeature(col) for col in dense_cols)

    if model_name == "ESMM":
        model = MixedESMM(all_feats).to(device)
    elif model_name == "PLE":
        model = PLE(
            features=all_feats,
            task_types=["classification", "classification"],
            n_level=2,
            n_expert_specific=2,
            n_expert_shared=2,
            expert_params={"dims": [128, 64], "dropout": 0.1},
            tower_params_list=[{"dims": [64, 32], "dropout": 0.1}, {"dims": [64, 32], "dropout": 0.1}],
        ).to(device)
    else:
        raise ValueError(f"Unsupported multi-task model: {model_name}")

    bs = int(cfg["ranking"]["batch_size"])
    epochs = int(cfg["ranking"]["epochs"])
    patience = int(cfg["ranking"]["patience"])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["ranking"]["lr"]))
    bce = torch.nn.BCELoss()

    n_tr = len(tr["y_click"])
    rng = np.random.default_rng(int(cfg["seed"]))
    best_score = -1.0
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
            xd = make_x_dict(tr["sparse"][idx], tr["dense"][idx], sparse_cols, dense_cols, device)
            yc = torch.from_numpy(tr["y_click"][idx]).float().to(device, non_blocking=True)
            yb = torch.from_numpy(tr["y_buy"][idx]).float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xd)
            p_c = torch.clamp(out[:, 0], 1e-6, 1.0 - 1e-6)
            p_b = torch.clamp(out[:, 1], 1e-6, 1.0 - 1e-6)
            loss = bce(p_c, yc) + bce(p_b, yb)
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            steps += 1

        va_ctr, va_ctcvr = predict_all(model, va, sparse_cols, dense_cols, bs * 2, device)
        va_ctr_auc = float(roc_auc_score(va["y_click"], va_ctr))
        va_ctcvr_auc = float(roc_auc_score(va["y_buy"], va_ctcvr))
        score = 0.5 * (va_ctr_auc + va_ctcvr_auc)
        print(f"  [{model_name} Ep {ep}/{epochs}] loss={loss_sum/steps:.4f} | val_ctr_auc={va_ctr_auc:.5f} | "
              f"val_ctcvr_auc={va_ctcvr_auc:.5f} | {time.time()-t_ep:.1f}s", flush=True)
        if score > best_score + 1e-4:
            best_score = score
            no_imp = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                print(f"  [{model_name}] Early stopping at epoch {ep} (best avg_auc={best_score:.5f})", flush=True)
                break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    te_ctr, te_ctcvr = predict_all(model, te, sparse_cols, dense_cols, bs * 2, device)
    # Derive pCVR = pCTCVR / max(pCTR, 1e-6) for CVR evaluation on clicked subset
    te_cvr = np.clip(te_ctcvr / np.clip(te_ctr, 1e-4, 1.0), 1e-6, 1.0 - 1e-6)

    clicked_mask = te["y_click"] == 1
    sub_mask = te["is_agent_subset"] == 1
    sub_clicked_mask = sub_mask & clicked_mask

    full_ctr = evaluate_binary_predictions(te["y_click"], te_ctr, te["session_id"])
    full_ctcvr = evaluate_binary_predictions(te["y_buy"], te_ctcvr, te["session_id"])
    full_cvr = evaluate_binary_predictions(te["y_buy"][clicked_mask], te_cvr[clicked_mask], te["session_id"][clicked_mask])

    sub_ctr = evaluate_binary_predictions(te["y_click"][sub_mask], te_ctr[sub_mask], te["session_id"][sub_mask])
    sub_ctcvr = evaluate_binary_predictions(te["y_buy"][sub_mask], te_ctcvr[sub_mask], te["session_id"][sub_mask])
    sub_cvr = evaluate_binary_predictions(te["y_buy"][sub_clicked_mask], te_cvr[sub_clicked_mask], te["session_id"][sub_clicked_mask])

    slice_ctr = evaluate_by_slices(te["y_click"], te_ctr, te["session_id"], te["slices"])
    slice_ctcvr = evaluate_by_slices(te["y_buy"], te_ctcvr, te["session_id"], te["slices"])

    tag = f"b10_{model_name.lower()}"
    out = {
        "method": f"B10_{model_name}_torch_rechub",
        "elapsed_sec": round(time.time() - t0, 2),
        "best_val_avg_auc": best_score,
        "full_test_ctr": full_ctr,
        "full_test_cvr": full_cvr,
        "full_test_ctcvr": full_ctcvr,
        "agent_subset_test_ctr": sub_ctr,
        "agent_subset_test_cvr": sub_cvr,
        "agent_subset_test_ctcvr": sub_ctcvr,
        "by_slices_ctr": slice_ctr,
        "by_slices_ctcvr": slice_ctcvr,
    }
    with open(rep_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[{model_name}] TEST -> CTR-AUC={full_ctr['AUC']:.4f}, CVR-AUC={full_cvr['AUC']:.4f}, "
          f"CTCVR-AUC={full_ctcvr['AUC']:.4f}, CTR-GAUC={full_ctr['GAUC']:.4f}, ECE={full_ctr['ECE']:.5f}", flush=True)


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
    print("[Step 7B] Loading rank feature splits into RAM...", flush=True)
    tr = load_split(feat_dir, "train")
    va = load_split(feat_dir, "val")
    te = load_split(feat_dir, "test")

    train_and_eval_mt("ESMM", cfg, meta, tr, va, te, device)
    train_and_eval_mt("PLE", cfg, meta, tr, va, te, device)


if __name__ == "__main__":
    main()
