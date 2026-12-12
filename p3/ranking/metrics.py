"""Shared ranking evaluation metrics: AUC, GAUC (session-weighted), LogLoss, ECE, and diagnostic slices."""
from collections import defaultdict
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_gauc(y_true: np.ndarray, y_prob: np.ndarray, session_ids: np.ndarray) -> float:
    groups = defaultdict(list)
    for idx, sid in enumerate(session_ids):
        groups[int(sid)].append(idx)
    weighted_sum = 0.0
    total_w = 0
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        yt = y_true[idxs]
        s = yt.sum()
        if s == 0 or s == len(yt):
            continue
        auc = roc_auc_score(yt, y_prob[idxs])
        w = len(idxs)
        weighted_sum += auc * w
        total_w += w
    return float(weighted_sum / total_w) if total_w > 0 else 0.0


def evaluate_binary_predictions(y_true: np.ndarray, y_prob: np.ndarray, session_ids: np.ndarray):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if len(y_true) == 0 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"n": int(len(y_true)), "AUC": None, "GAUC": None, "LogLoss": None, "ECE": None}
    return {
        "n": int(len(y_true)),
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "GAUC": compute_gauc(y_true, y_prob, session_ids),
        "LogLoss": float(log_loss(y_true, y_prob)),
        "ECE": compute_ece(y_true, y_prob),
    }


def evaluate_by_slices(y_true, y_prob, session_ids, slices_dict: dict):
    out = {}
    for slice_name, arr in slices_dict.items():
        out[slice_name] = {}
        for val in np.unique(arr):
            mask = arr == val
            out[slice_name][str(val)] = evaluate_binary_predictions(y_true[mask], y_prob[mask], session_ids[mask])
    return out
