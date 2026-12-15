"""Shared exposure evaluation, independent of model and dataset imports."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from metrics import compute_ece

S = "session_id"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def evaluate(f, score, buy=None, raw=False):
    g = f[[S, "target_item_id", "is_clicked", "is_purchased"]].copy()
    g["p"] = score
    check(g.p.notna().all(), "missing score")
    g.sort_values(
        [S, "p", "target_item_id"], ascending=[True, False, True], inplace=True
    )
    by = g.groupby(S)
    n = by.size()

    def auc(col, p):
        y = g[col]
        positives = by[col].sum().astype(np.float64)  # int8 overflows at 11 hits
        ranks = g.groupby(S)[p].rank(method="average")
        return ((ranks * y).groupby(g[S]).sum() - positives * (positives + 1) / 2) / (
            positives * (n - positives)
        ).replace(0, np.nan)

    a = auc("is_clicked", "p")
    w = n.where(a.notna(), 0)
    info = dict(
        rows=len(f),
        sessions=len(n),
        mixed=int((w > 0).sum()),
        GAUC=(w * a).sum() / w.sum() if w.sum() else None,
    )
    if buy is not None:
        g["buy"] = pd.Series(buy, index=f.index)
        v = auc("is_purchased", "buy")
        valid = v.notna()
        info.update(
            buy_mixed=valid.sum(),
            CTCVR_GAUC=np.average(v[valid], weights=n[valid]) if valid.any() else None,
        )
    if not raw:
        info.update(
            ECE=compute_ece(g.is_clicked.to_numpy(), g.p.to_numpy()),
            LogLoss=log_loss(g.is_clicked, g.p.astype(float), labels=[0, 1]),
        )
    rank = by.cumcount() + 1
    y = g.is_clicked
    hits = by.is_clicked.sum()
    for k in (5, 10):
        disc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, k + 2)))]
        dcg = (y * (rank <= k) / np.log2(rank + 1)).groupby(g[S]).sum()
        info["NDCG" + str(k)] = (
            (dcg / disc[hits.clip(upper=k).astype(int)]).fillna(0).mean()
        )
    info["MRR10"] = (y * (rank <= 10) / rank).groupby(g[S]).max().mean()
    check(a.dropna().between(0, 1).all(), "invalid session AUC")
    return info, pd.DataFrame(dict(auc=a, w=w))


def bootstrap(pairs, reps):
    results = {}
    for name, (left, right) in pairs.items():
        check(
            left.index.equals(right.index) and left.w.equals(right.w),
            "unpaired " + name,
        )
        keep = left.w > 0
        d = (left.auc - right.auc)[keep].to_numpy()
        w = left.w[keep].to_numpy()
        if not len(w):
            continue
        rng = np.random.default_rng(42)
        samples = []
        for start in range(0, reps, 100):
            i = rng.integers(len(w), size=(min(100, reps - start), len(w)))
            samples.extend(np.average(d[i], axis=1, weights=w[i]))
        s = np.array(samples)
        delta = np.average(d, weights=w)
        results[name] = dict(
            n=len(w),
            delta=delta,
            ci=np.quantile(s, [0.025, 0.975]).tolist(),
            p=(1 + (np.abs(s - delta) >= abs(delta)).sum()) / (reps + 1),
        )
    secondary = sorted(
        (k for k in results if k != "primary"), key=lambda k: results[k]["p"]
    )
    adj = 0
    for i, k in enumerate(secondary):
        adj = max(adj, min(1, results[k]["p"] * (len(secondary) - i)))
        results[k]["holm"] = adj
    return results
