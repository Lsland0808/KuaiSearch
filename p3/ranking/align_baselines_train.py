#!/usr/bin/env python3
"""Track 2 Training: Train B8 (DIN), B9 (DCN-V2), and B10 (ESMM) on the exact
Phase 3-4 3.46M full-request training split across 5 locked seeds.

Guarantees bit-for-bit protocol alignment with Phase 3-4 D6 (PLE Base):
  - Reads frozen Phase 3-4 shards read-only (never modifies runs/phase3_4/full-v1/).
  - Uses exact scale_data.encode(..., scale_idx=3) vocabularies and dense stats
    with log_item_imp = 0.0 and item_hist_ctr = 0.0.
  - Reconstructs hist_click_seq (len=20, right-truncated, left-aligned zero-padded)
    for B8_DIN_base only, mapped via the exact 3.46M train target_item_id vocab.
  - Fixed 5 seeds: [42, 2026, 3407, 1234, 5678].
  - Saves pred.npy, validation.json, timing.json per (model, seed).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))

SEEDS = [42, 2026, 3407, 1234, 5678]
DEFAULT_P34 = Path("runs/phase3_4/full-v1")
SEQ_LEN = 20


def encode_hist_click_sequences(
    seqs: List, item_vocab_index: pd.Index, seq_len: int = SEQ_LEN
) -> np.ndarray:
    """Right-truncate each click history to `seq_len`, left-align, map via vocab (+1, unseen->0)."""
    n = len(seqs)
    out = np.zeros((n, seq_len), dtype=np.int32)
    flat_ids: List[int] = []
    flat_rows: List[int] = []
    flat_cols: List[int] = []
    for i, seq in enumerate(seqs):
        if seq is None:
            continue
        arr = list(seq)
        if not arr:
            continue
        tail = arr[-seq_len:]
        for j, iid in enumerate(tail):
            flat_rows.append(i)
            flat_cols.append(j)
            flat_ids.append(int(iid))
    if flat_ids:
        mapped = item_vocab_index.get_indexer(np.asarray(flat_ids, dtype=np.int64)) + 1
        out[np.asarray(flat_rows, dtype=np.int64), np.asarray(flat_cols, dtype=np.int64)] = mapped.astype(np.int32)
    return out


def build_base_data_and_vocab(p34_dir: Path, smoke: bool = False):
    """Load frozen Phase 3-4 shards read-only and encode scale_idx=3 (3.46M train)."""
    from paired_metrics import check
    from robust_queue import read
    from scale_data import Y, encode, frame as build_frame
    from unified_rerank import D, K, audit, load_split

    recon = read(p34_dir / "dataset_reconstruction.json")
    counts = [int(s[1]) for s in recon["scales"]]
    shard_paths = sorted(p34_dir.glob("shard*.parquet"), key=lambda p: int(p.stem.replace("shard", "")))
    check(len(shard_paths) > 0, f"No shard*.parquet found in {p34_dir}")
    frames = [pd.read_parquet(p) for p in shard_paths]
    data = pd.concat(frames, ignore_index=True)

    r = audit({s: load_split(D / "collab_features", s) for s in ["train", "val", "test"]})
    # Test frame with Base features matches agent_subset_test_rank.parquet
    test = build_frame(D / "agent_subset_test_rank.parquet", D / "agent_outputs/agent_item_evidence_test.parquet")
    check(np.array_equal(test[K + Y], r[K + Y]), "test key/label mismatch")

    if smoke:
        train_lim = min(8000, counts[-1])
        val_start = counts[-1]
        val_end = min(len(data), val_start + 2000)
        data = pd.concat([data.iloc[:train_lim], data.iloc[val_start:val_end]], ignore_index=True)
        counts = [min(1500, train_lim), min(2500, train_lim), min(4000, train_lim), train_lim]

    encoded = encode(data, counts, test, 3)
    train_df = encoded[0][0]
    item_counts = train_df["target_item_id"].value_counts()
    item_vocab_index = item_counts[item_counts >= 2].index.sort_values()
    return encoded, item_vocab_index, test, counts


def load_or_build_hist_click_cache(
    cache_dir: Path,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    item_vocab_index: pd.Index,
    smoke: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct hist_click_seq (len=20) from rank_clean.parquet + agent_subset_test_rank.parquet."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "smoke" if smoke else "full"
    paths = [cache_dir / f"hist_click_{s}_{tag}.npy" for s in ("train", "val", "test")]
    if all(p.exists() for p in paths):
        arrs = [np.load(p) for p in paths]
        if (
            arrs[0].shape == (len(train_frame), SEQ_LEN)
            and arrs[1].shape == (len(val_frame), SEQ_LEN)
            and arrs[2].shape == (len(test_frame), SEQ_LEN)
        ):
            return arrs[0], arrs[1], arrs[2]

    import duckdb
    from paired_metrics import S, check
    from unified_rerank import D

    con = duckdb.connect()
    con.execute("set threads=8")

    def join_split_seqs(df: pd.DataFrame, parquet_path: Path, where_clause: str) -> List:
        keys = df[[S, "target_item_id"]].copy()
        keys["_row_idx"] = np.arange(len(keys), dtype=np.int64)
        con.register("keys_tbl", keys)
        res = con.execute(
            f"""
            SELECT k._row_idx, r.recently_clicked_item_ids
            FROM keys_tbl k
            LEFT JOIN '{parquet_path}' r
              ON k.session_id = r.session_id
             AND k.target_item_id = r.target_item_id
             {where_clause}
            ORDER BY k._row_idx
            """
        ).fetchdf()
        con.unregister("keys_tbl")
        check(len(res) == len(df), f"Ambiguous/missing join rows for {parquet_path}: {len(res)} vs {len(df)}")
        return res["recently_clicked_item_ids"].tolist()

    tr_seqs = join_split_seqs(train_frame, D / "rank_clean.parquet", "AND r.split = 'train'")
    va_seqs = join_split_seqs(val_frame, D / "rank_clean.parquet", "AND r.split = 'train'")
    te_seqs = join_split_seqs(test_frame, D / "agent_subset_test_rank.parquet", "")
    con.close()

    tr_h = encode_hist_click_sequences(tr_seqs, item_vocab_index, SEQ_LEN)
    va_h = encode_hist_click_sequences(va_seqs, item_vocab_index, SEQ_LEN)
    te_h = encode_hist_click_sequences(te_seqs, item_vocab_index, SEQ_LEN)
    for arr, p in zip((tr_h, va_h, te_h), paths):
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(p)
    return tr_h, va_h, te_h


def _make_fuxictr_model(
    model_name: str,
    sizes: Dict[str, int],
    ckpt_dir: Path,
    emb_dim: int,
    lr: float,
    seed: int,
    device,
):
    import torch
    from prepare_collab_features import BASE_DENSE_COLS, BASE_SPARSE_COLS
    from unified_rerank import CFG

    ext_dir = Path(CFG["paths"]["external_dir"])
    sys.path.insert(0, str(ext_dir / "FuxiCTR"))
    from fuxictr.features import FeatureMap

    include_seq = model_name == "B8_DIN_base"
    fmap = FeatureMap(dataset_id=f"aligned_{model_name}", data_dir=str(ckpt_dir))
    fmap.features = {}
    for col in BASE_SPARSE_COLS:
        spec = {"source": "", "type": "categorical", "vocab_size": int(sizes[col]), "padding_idx": 0}
        if include_seq and col == "target_item_id":
            spec["share_embedding"] = "target_item_id"
        fmap.features[col] = spec
    if include_seq:
        fmap.features["hist_click_seq"] = {
            "source": "",
            "type": "sequence",
            "vocab_size": int(sizes["target_item_id"]),
            "padding_idx": 0,
            "max_len": SEQ_LEN,
            "share_embedding": "target_item_id",
        }
    for col in BASE_DENSE_COLS:
        fmap.features[col] = {"source": "", "type": "numeric"}
    fmap.labels = ["is_clicked"]
    fmap.set_column_index()
    fmap.default_emb_dim = emb_dim

    common_kw = dict(
        feature_map=fmap,
        gpu=0 if device.type == "cuda" else -1,
        learning_rate=lr,
        embedding_dim=emb_dim,
        net_dropout=0.1,
        batch_norm=True,
        verbose=0,
        model_root=str(ckpt_dir / f"_fuxi_{model_name}_{seed}"),
        metrics=["AUC"],
        optimizer="adam",
        loss="binary_crossentropy",
    )
    torch.manual_seed(seed)
    if include_seq:
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DIN/src"))
        from DIN import DIN
        model = DIN(
            model_id=f"{model_name}_{seed}",
            dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            attention_hidden_units=[64, 32],
            attention_activations="Dice",
            din_target_field=[("target_item_id",)],
            din_sequence_field=[("hist_click_seq",)],
            din_use_softmax=False,
            **common_kw,
        )
    else:
        sys.path.insert(0, str(ext_dir / "FuxiCTR/model_zoo/DCNv2/src"))
        from DCNv2 import DCNv2
        model = DCNv2(
            model_id=f"{model_name}_{seed}",
            model_structure="parallel",
            parallel_dnn_hidden_units=[256, 128, 64],
            dnn_activations="ReLU",
            num_cross_layers=3,
            **common_kw,
        )
    return model.to(device), include_seq


def _make_esmm_model(sizes: Dict[str, int], emb_dim: int, seed: int, device):
    import torch
    from torch_rechub.basic.features import DenseFeature, SparseFeature
    from prepare_collab_features import BASE_DENSE_COLS, BASE_SPARSE_COLS
    from train_multitask import MixedESMM

    torch.manual_seed(seed)
    feats = [SparseFeature(c, vocab_size=int(sizes[c]), embed_dim=emb_dim) for c in BASE_SPARSE_COLS] + [
        DenseFeature(c) for c in BASE_DENSE_COLS
    ]
    return MixedESMM(feats).to(device)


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
    import torch
    from sklearn.metrics import log_loss, roc_auc_score
    from paired_metrics import S, check, evaluate
    from prepare_collab_features import BASE_DENSE_COLS, BASE_SPARSE_COLS
    from robust_features import saturation
    from scale_data import DN, SP
    from unified_rerank import CFG, save

    t0 = time.time()
    frames, sizes, sp_all, dn_all = encoded
    tr_f, va_f, te_f = frames
    sp_idx = [SP.index(c) for c in BASE_SPARSE_COLS]
    dn_idx = [DN.index(c) for c in BASE_DENSE_COLS]

    sp_base = [a[:, sp_idx] for a in sp_all]
    dn_base = [a[:, dn_idx] for a in dn_all]
    y_click = [f["is_clicked"].to_numpy(np.float32) for f in frames]
    y_buy = [f["is_purchased"].to_numpy(np.float32) for f in frames]

    model_dir = out_dir / "ranking" / f"{model_name}-{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    emb_dim = int(CFG["ranking"]["embed_dim"])
    is_esmm = model_name == "B10_ESMM_base"
    include_seq = model_name == "B8_DIN_base"

    if is_esmm:
        model = _make_esmm_model(sizes, emb_dim, seed, device)
    else:
        model, include_seq = _make_fuxictr_model(model_name, sizes, model_dir, emb_dim, lr, seed, device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCELoss()

    def build_batch(split_i: int, ix):
        d = {}
        sb = torch.from_numpy(sp_base[split_i][ix]).long().to(device, non_blocking=True)
        db = torch.from_numpy(dn_base[split_i][ix]).float().to(device, non_blocking=True)
        for j, c in enumerate(BASE_SPARSE_COLS):
            d[c] = sb[:, j]
        for j, c in enumerate(BASE_DENSE_COLS):
            d[c] = db[:, j]
        if include_seq and hist_arrays is not None:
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
                    p = model(bd)["y_pred"].squeeze(-1).float().cpu().numpy().reshape(-1, 1)
                    out = p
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
        score = va_gauc
        print(
            f"[{model_name} seed={seed} ep={ep}/{max_epochs}] val_AUC={va_auc:.5f} val_GAUC={va_gauc:.5f} "
            f"val_LL={va_ll:.5f} sat={va_sat:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p34-dir", default=str(DEFAULT_P34))
    parser.add_argument("--out-dir", default="runs/aligned_eval")
    parser.add_argument("--models", default="B8_DIN_base,B9_DCNv2_base,B10_ESMM_base")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]

    encoded, item_vocab_index, test_df, _ = build_base_data_and_vocab(Path(args.p34_dir), smoke=args.smoke)
    hist_arrays = None
    if "B8_DIN_base" in models:
        hist_arrays = load_or_build_hist_click_cache(
            out_dir / "cache",
            encoded[0][0],
            encoded[0][1],
            test_df,
            item_vocab_index,
            smoke=args.smoke,
        )

    for m in models:
        for seed in seeds:
            model_dir = out_dir / "ranking" / f"{m}-{seed}"
            if args.resume and (model_dir / "pred.npy").exists() and (model_dir / "validation.json").exists():
                print(f"[SKIP] {m}-{seed} already completed.", flush=True)
                continue
            train_one(
                model_name=m,
                seed=seed,
                encoded=encoded,
                hist_arrays=hist_arrays,
                out_dir=out_dir,
                batch_size=args.batch_size,
                epochs=args.epochs,
                patience=args.patience,
                lr=args.lr,
                smoke=args.smoke,
                device=device,
            )


if __name__ == "__main__":
    main()
