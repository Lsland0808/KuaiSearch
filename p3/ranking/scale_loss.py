"""Whole-session batching, ranking objectives and validation-only selection."""

import numpy as np
import torch
from torch.nn import functional as F

OBJECTIVES = ["BCE", "RankNet", "Listwise", "LambdaRank"]
DROP = [
    [],
    [],
    ["has_explicit_budget", "budget_delta"],
    [
        "hard_price_state_id",
        "hard_brand_state_id",
        "hard_category_state_id",
        "soft_pref_match_ratio",
        "missing_attr_mask",
    ],
    ["complexity_id", "scenario_tag_id"],
    ["tool_turns_id", "relax_level_id"],
    ["agent_relevance_conf"],
    ["price_missing_mask"],
]


def batches(groups, limit=1024):
    batch = []
    n = 0
    for group in groups:
        if batch and n + len(group) > limit:
            yield batch
            batch = []
            n = 0
        batch.append(group)
        n += len(group)
    if batch:
        yield batch


def ranking(z, y, sizes, obj, chunk=128):
    # y is a CPU array so that enumerating positives never synchronizes CUDA.
    losses = []
    start = 0
    for n in sizes:
        a = y[start : start + n]
        s = z[start : start + n]
        start += n
        k = int(a.sum())
        if not 0 < k < n:
            continue
        pos = torch.as_tensor(np.flatnonzero(a), device=z.device)
        if obj == 2:
            losses.append(-F.log_softmax(s, 0)[pos].mean())
            continue
        neg = torch.as_tensor(np.flatnonzero(a == 0), device=z.device)
        if obj == 3:
            with torch.no_grad():
                order = s.detach().argsort(descending=True, stable=True)
                ranks = order.argsort()
                discount = (ranks < 10) / torch.log2(ranks.float() + 2)
                discount = (
                    discount
                    / (
                        1 / torch.log2(torch.arange(min(k, 10), device=z.device) + 2.0)
                    ).sum()
                )
        total = 0
        for p in pos.split(chunk):
            v = F.softplus(s[neg][None, :] - s[p][:, None])
            if obj == 3:
                v = v * (discount[p][:, None] - discount[neg][None, :]).abs()
            total = total + v.sum()
        losses.append(total / (k * (n - k)))
    assert start == len(z)
    return torch.stack(losses).sum() if losses else z.sum() * 0


def choose(rows, seeds):
    scores = {}
    for obj, name in enumerate(OBJECTIVES):
        keys = [(f"E{2*obj+i}", s) for i in range(2) for s in seeds]
        if not all(k in rows for k in keys):
            continue
        data = np.array(
            [
                [
                    rows[k][c]
                    for c in ["GAUC", "NDCG10", "LogLoss", "seconds", "saturation"]
                ]
                for k in keys
            ],
            float,
        )
        if not np.isfinite(data).all():
            continue
        g, n, l, t, _ = data.mean(0)
        scores[name] = dict(
            gauc=g,
            ndcg=n,
            loss=l,
            seconds=t,
            sat=data[:, -1].reshape(2, -1).mean(1).max(),
        )
    if not scores:
        raise ValueError("no complete objective")
    good = [k for k, v in scores.items() if v["sat"] < 0.01]

    def key(k):
        v = scores[k]
        return (
            0 if good else v["sat"],
            -v["gauc"],
            -v["ndcg"],
            v["loss"],
            v["seconds"],
        )

    winner = min(good or scores, key=key)
    return dict(
        winner=winner,
        index=OBJECTIVES.index(winner),
        sufficient=bool(good),
        scores=scores,
    )


def guard(old, new, resume):
    if old is not None and (old != new or not resume):
        raise ValueError("resume requires identical manifest")
