"""Numerical policies, validation selection and deterministic whole-session sampling."""

import numpy as np
import pandas as pd

SEEDS = [42, 2026, 3407, 1234, 5678]
BEHAVIOR = ["tool_turns_id", "relax_level_id"]
BOUNDED = [
    "price_missing_mask",
    "missing_attr_mask",
    "agent_relevance_conf",
    "soft_pref_match_ratio",
]


def saturation(p):
    return float(np.mean((p < 1e-4) | (p > 1 - 1e-4)))


def select(rows):
    scores = {}
    for v in range(2, 7):
        group = rows[rows.variant == v]
        if group.empty or not np.isfinite(group[["loss", "auc", "sat"]]).all().all():
            continue
        scores[v] = dict(
            saturation=float(group[group.rate > 0].sat.mean()),
            loss=float(group.loss.mean()),
            auc=float(group[group.rate == 0].auc.mean()),
        )
    eligible = [v for v, s in scores.items() if s["saturation"] < 0.01]

    def order(v):
        s = scores[v]
        return (0 if eligible else s["saturation"], s["loss"], -s["auc"], v)

    return dict(
        winner=min(eligible or scores, key=order),
        sufficient=bool(eligible),
        scores=scores,
    )


def pick(frame, limit):
    # Interleave the randomized strata in proportion to their request counts.
    f = frame.sample(frac=1, random_state=42).copy()
    strata = f.groupby(["query_complexity", "user_activity"], dropna=False)
    f["fraction"] = (strata.cumcount() + 0.5) / strata["n"].transform("size")
    f = f.sort_values("fraction", kind="stable")
    return f[f.n.cumsum() - f.n < limit]


class Features:
    def __init__(self, meta, raw, stats):
        self.meta = meta
        self.raw = raw
        self.stats = stats

    def apply(self, data, split, v, rate=0, seed=42, epoch=0):
        raw = self.raw[split]
        cols = self.meta["all_dense_cols"]
        sp = self.meta["all_sparse_cols"]
        z = dict(data, dense=data["dense"].copy(), sparse=data["sparse"].copy())
        d = z["dense"]
        d[:, [cols.index(c) for c in ("log_item_imp", "item_hist_ctr")]] = 0

        def put(c, val):
            mean, std = self.stats[c]
            direct = (v >= 4 and c in BOUNDED) or (v == 3 and c == BOUNDED[0])
            d[:, cols.index(c)] = val if direct else (val - mean) / std

        if v >= 3:
            for c in BOUNDED if v >= 4 else BOUNDED[:1]:
                put(c, raw[c])
        if rate:
            ids = raw["item"]
            available = raw["price_missing_mask"] == 0
            unique = np.unique(ids[available])
            sample = np.random.default_rng([seed, epoch]).permutation(unique)[
                : round(rate * len(unique))
            ]
            mask = available & np.isin(ids, sample)
            for col, value in [
                ("price_missing_mask", 1.0),
                ("budget_delta", 0.0),
                ("missing_attr_mask", np.minimum(1.0, raw["missing_attr_mask"] + 0.5)),
                ("log_price", 0.0),
            ]:
                put(col, np.where(mask, value, raw[col]))
            z["sparse"][mask, sp.index("hard_price_state_id")] = self.stats["unknown"]
        if v >= 4:
            np.clip(d, -5, 5, out=d)
        if not np.isfinite(d).all():
            raise FloatingPointError("invalid dense feature")
        return z
