"""Evaluate only after the winner has been frozen; test is exploratory."""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from unified_rerank import S, evaluate, bootstrap, save, check
from robust_features import saturation

PAIRS = "R2-R1 R3-R1 R4-R1 R5-R4 R6-R4 B2-B1 B5-B4 B8-B7 B2-B0 B5-B3 B8-B6 C2-C1 C2-C3 C4-C0 C5-C1 C6-C5 C6-C7 C6-C4 C6-C0".split()


def panels(r):
    yield "exposure", r
    yield "B4", r[r.b.notna()]
    yield "Ours", r[r.o.notna()]
    yield "union", r[r.jaccard.notna()]


def measure(f, p, buy):
    x = p[f.index]
    y = f.is_clicked
    info, per = evaluate(f, x, None if buy is None else buy[f.index])
    info.update(
        AUC=roc_auc_score(y, x) if y.nunique() > 1 else None,
        Brier=np.mean((y - x) ** 2),
        saturation=saturation(x),
        nan=int(np.isnan(x).sum()),
        inf=int(np.isinf(x).sum()),
        q01=np.quantile(x, 0.01),
        q50=np.median(x),
        q99=np.quantile(x, 0.99),
        mean_ctr=x.mean(),
    )
    return info, per


def report(q, r):
    out = q.out
    if q.smoke:
        r = r.iloc[:2048]
    check(len(q.tasks) == 24 * len(q.seeds), "incomplete matrix")
    rows = []
    slices = []
    stats = {}
    for (label, seed), folder in q.tasks.items():
        p = np.load(folder / "ctr.npy")
        buy = np.load(folder / "buy.npy") if (folder / "buy.npy").exists() else None
        timing = json.loads((folder / "metrics.json").read_text())
        for pool, f in panels(r):
            if f.empty:
                continue
            info, a = measure(f, p, buy)
            if not q.smoke:
                check(
                    info["mixed"]
                    == dict(exposure=2043, B4=507, Ours=508, union=588)[pool],
                    "GAUC population changed",
                )
            rows.append(dict(model=label, seed=seed, pool=pool, **info, **timing))
            stats.setdefault((pool, label), []).append(a)
            if pool == "exposure":
                valid = a[a.w > 0]
                for sid in valid.sample(min(5, len(valid)), random_state=seed).index:
                    g = f[f[S] == sid]
                    np.testing.assert_allclose(
                        a.loc[sid, "auc"],
                        roc_auc_score(g.is_clicked, p[g.index]),
                        atol=1e-10,
                    )
            if pool not in ("union", "exposure"):
                continue
            for field in [
                "missing",
                "query_complexity",
                "user_activity",
                "item_popularity",
                "turns",
                "relaxed",
            ]:
                for level, g in f.groupby(field, dropna=False):
                    result, _ = measure(g, p, buy)
                    slices.append(
                        dict(
                            model=label,
                            seed=seed,
                            pool=pool,
                            field=field,
                            level=level,
                            **result,
                        )
                    )
    table = pd.DataFrame(rows)
    for prefix, name in [
        ("R", "a_ablation"),
        ("B", "b_cross_model"),
        ("C", "c_alignment"),
    ]:
        table[table.model.str.startswith(prefix)].to_csv(
            out / f"phase3_3{name}.csv", index=False
        )
    pd.DataFrame(slices).to_csv(out / "saturation_analysis.csv", index=False)
    avg = table.groupby(["pool", "model"])[
        ["GAUC", "NDCG10", "ECE", "LogLoss", "saturation", "Brier"]
    ].agg(["mean", "std", "min", "max"])
    avg.to_csv(out / "multiseed_results.csv")

    def mean(key):
        a = stats[key]
        return a[0].assign(auc=pd.concat([f.auc for f in a], axis=1).mean(axis=1))

    pairs = {}
    for pool in table.pool.unique():
        for contrast in PAIRS:
            left, right = contrast.split("-")
            key = (
                "primary"
                if (pool, contrast) == ("union", "C6-C4")
                else pool + "/" + contrast
            )
            pairs[key] = (mean((pool, left)), mean((pool, right)))
    result = bootstrap(pairs, 100 if q.smoke else 10000)
    save(out / "bootstrap_results.json", result)
    if not q.smoke:
        check(result["primary"]["n"] == 588, "primary missing")
    lines = [
        "# Phase 3-3 探索性评测",
        "仅使用有曝光标签的候选。完整测试集此前已经用于分析，不用于本轮选择模型。",
        "## 验证集晋级",
        (out / "selected_variant.json").read_text(),
        "## 统一曝光并集上的配对 GAUC 差值",
    ]
    for contrast in PAIRS:
        key = "primary" if contrast == "C6-C4" else "union/" + contrast
        if key not in result:
            continue
        m = result[key]
        lo, hi = m["ci"]
        sig = "提升" if lo > 0 else "下降" if hi < 0 else "证据不足"
        if m.get("holm", m["p"]) >= 0.05:
            sig = "证据不足"
        lines.append(
            f"- {contrast} {m['delta']:+.5f}，95% CI [{lo:.5f}, {hi:.5f}]，p={m['p']:.5f}，{sig}"
        )
    lines += [
        "## 分池均值与波动",
        "同一请求配对，先平均种子再重采样请求。C6−C4 为主比较，其余使用 Holm 校正。校准、饱和及排序分别解读。",
        "```",
        avg.to_string(),
        "```",
        "## 请求分布及生成成本",
        (out / "agent_alignment.json").read_text(),
        "切片见 saturation_analysis.csv。推理耗时按 50 行计，未包含 Agent 和检索。上游 BGE 和目录价格沿用原资产，未按请求时间重建。",
    ]
    (out / "phase3_3_summary.md").write_text("\n\n".join(lines))
