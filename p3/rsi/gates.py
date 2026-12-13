"""Session-paired statistics and bounded edits. No model or test data access."""

import numpy as np


def components(df, idx):
    def col(k):
        return df[k].to_numpy()[idx]

    def avg(k):
        return np.nanmean(col(k), axis=-1)

    g = (col("G") * col("W")).sum(axis=-1) / col("W").sum(axis=-1)
    return avg("R50"), avg("S"), g, avg("tokens"), avg("ms")


def utility(df, ref, bloat, idx, group="rrsi", cost=0.03, length=0.005):
    r, s, g, t, l = components(df, idx)
    c = 0.5 * (
        t / ref.tokens.to_numpy()[idx].mean(axis=-1)
        + l / ref.ms.to_numpy()[idx].mean(axis=-1)
    )
    j = (
        (0.4 * r + 0.25 * s) / 0.65
        if group == "no_rank"
        else 0.4 * r + 0.25 * s + 0.35 * g
    )
    u = (
        j
        if group in ["no_cost", "naive"]
        else j - cost * np.maximum(c - 1, 0) - length * bloat
    )
    return dict(R=r, S=s, G=g, C=c, J=j, U=u)


def paired(a, b, ref, ba, bb, n, group="rrsi", seed=42):
    assert a.index.equals(b.index) and a.index.equals(ref.index)
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in ["R", "G", "U", "J", "S", "C"]}
    for _ in range(10):
        idx = rng.integers(0, len(a), size=(n, len(a)))
        x = utility(a, ref, ba, idx, group)
        y = utility(b, ref, bb, idx, group)
        valid = np.isfinite(x["J"] + y["J"])
        for k in samples:
            samples[k].extend((x[k] - y[k])[valid].tolist())
        if len(samples["J"]) >= n:
            break
    if len(samples["J"]) < n:
        return {}
    result = {}
    for k, v in samples.items():
        v = np.array(v[:n])
        result[k] = dict(
            ci=np.percentile(v, [2.5, 97.5]).tolist(),
            p=(1 + int((v <= 0).sum())) / (n + 1),
        )
    return result


def decide(old, new, prev, trial, ci, group, gate):
    if (
        new.ok.mean() < 0.98
        or new.ok.mean() < old.ok.mean() - 0.005 - 1e-9
        or new["empty"].mean() >= 0.02
    ):
        return "invalid-output"
    gain = trial["J"] - prev["J"]
    if not np.isfinite(gain) or gain <= (0 if group == "naive" else gate["gain"]):
        return "gain"
    if group != "naive" and (not ci or ci["J"]["ci"][0] < 0):
        return "unstable"
    if trial["U"] <= prev["U"]:
        return "cost"
    return "eligible"


def pick(records):
    valid = [x for x in records if x["reason"] == "eligible"]
    return min(
        valid, key=lambda r: (-r["delta"]["U"], r["score"]["C"], r["id"]), default=None
    )


def holm(values):
    order = sorted(values, key=values.get)
    result = {}
    bound = 0
    for i, k in enumerate(order):
        bound = max(bound, min(1, (len(order) - i) * values[k]))
        result[k] = bound
    return result
