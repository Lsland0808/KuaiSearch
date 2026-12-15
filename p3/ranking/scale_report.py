"""Frozen-test evaluation and paired, seed-averaged inference."""

import ctypes as ct
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from robust_report import panels, measure
from robust_queue import read
from unified_rerank import S, save, check, bootstrap


def plot(out, name, title, ticks, series):
    # Use the host librsvg/cairo runtime without changing the shared Python environment.
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="500"><rect width="900" height="500" fill="white"/>'
    ]

    def label(x, y, s, color="#152c42"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif" font-size="17" text-anchor="middle">{s}</text>'
        )

    label(450, 32, title)
    a = np.array(list(series.values()))
    low, high = (
        (a.min() - 0.002, a.max() + 0.002)
        if len(series) > 1
        else (min(0, a.min()) - 0.002, max(0, a.max()) + 0.002)
    )

    def y(v):
        return 420 - 320 * (v - low) / (high - low)

    x = np.linspace(140, 820, len(ticks))
    for v in np.linspace(low, high, 6):
        svg.append(f'<path d="M100 {y(v)} H860" stroke="#d7e2eb"/>')
        label(52, y(v) + 5, f"{v:.4f}")
    for xx, t in zip(x, ticks):
        label(xx, 460, t)
    for i, (k, vals) in enumerate(series.items()):
        color = ["#16649b", "#be5324"][i]
        label(350 + i * 210, 66, k, color)
        points = " ".join(f"{u},{y(v)}" for u, v in zip(x, vals))
        if len(series) > 1:
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>'
            )
        for u, v in zip(x, vals):
            if len(series) == 1:
                svg.append(
                    f'<path d="M{u} {y(0)} V{y(v)}" stroke="{color}" stroke-width="28"/>'
                )
            svg.append(f'<circle cx="{u}" cy="{y(v)}" r="5" fill="{color}"/>')
    raw = ("".join(svg) + "</svg>").encode()
    lib = ct.CDLL("librsvg-2.so.2")
    cairo = ct.CDLL("libcairo.so.2")
    ptr = ct.c_void_p

    def call(func, *args):
        func.restype = ptr
        p = func(*args)
        check(p, "render")
        return ptr(p)

    handle = call(lib.rsvg_handle_new_from_data, raw, ct.c_size_t(len(raw)), None)
    surface = call(cairo.cairo_image_surface_create, 0, 900, 500)
    ctx = call(cairo.cairo_create, surface)
    check(lib.rsvg_handle_render_cairo(handle, ctx), "svg")
    check(
        cairo.cairo_surface_write_to_png(surface, str(out / name).encode()) == 0, "png"
    )
    cairo.cairo_destroy(ctx)
    cairo.cairo_surface_destroy(surface)
    ct.CDLL("libgobject-2.0.so.0").g_object_unref(handle)


def comparisons(stats, winner, smoke):
    results = {}
    for pool in ["union", "exposure", "B4", "Ours"]:
        avg = {
            k: pd.concat(v).groupby(level=0).mean()
            for (p, k), v in stats.items()
            if pool == p
        }

        def diff(a, b):
            return avg[a].assign(auc=avg[a].auc - avg[b].auc)

        stages = [
            ("A", "D7-D6", "D1-D0 D3-D2 D5-D4 D6-D0 D7-D1"),
            (
                "B",
                f"E{2*winner+1}-E1" if winner else "",
                "E2-E0 E3-E1 E4-E0 E5-E1 E6-E0 E7-E1",
            ),
            ("C", "F1-F0", "F1-F2 F1-F3 F1-F4 F1-F5 F1-F6 F1-F7"),
        ]
        for stage, primary, aux in stages:
            pairs = {}
            for label in aux.split():
                if label != primary:
                    a, b = label.split("-")
                    pairs[label] = avg[a], avg[b]
            if stage == "A":
                pairs["(D7-D6)-(D1-D0)"] = diff("D7", "D6"), diff("D1", "D0")
            if primary and (stage != "C" or winner):
                a, b = primary.split("-")
                pairs["primary"] = avg[a], avg[b]
            tests = bootstrap(pairs, 100 if smoke else 10000)
            if primary:
                tests[primary] = (
                    tests.pop("primary")
                    if "primary" in tests
                    else results[pool + "-A"]["D7-D6"]
                )
            results[pool + "-" + stage] = tests
    return results


def report(out, r, tasks, seeds, winner, smoke):
    rows = []
    slices = []
    stats = {}
    cost = []
    check(len(tasks) == 24 * len(seeds), "matrix")
    for path in sorted(set(tasks.values())):
        aliases = [k for k, v in tasks.items() if v == path]
        p, buy = np.load(path / "pred.npy").T
        cost.append(
            dict(
                task=path.name,
                **read(path / "validation.json"),
                **read(path / "timing.json"),
            )
        )
        for pool, f in panels(r):
            info, a = measure(f, p, buy)
            check(
                (info["rows"], info["mixed"])
                == dict(
                    exposure=(118532, 2043),
                    B4=(8596, 507),
                    Ours=(8212, 508),
                    union=(9960, 588),
                )[pool],
                "population",
            )
            for sid in a[a.w > 0].sample(5, random_state=aliases[0][1]).index:
                g = f[f[S] == sid]
                np.testing.assert_allclose(
                    a.loc[sid, "auc"],
                    roc_auc_score(g.is_clicked, p[g.index]),
                    atol=1e-10,
                )
            for label, seed in aliases:
                rows.append(
                    dict(model=label, seed=seed, pool=pool, task=path.name, **info)
                )
                stats.setdefault((pool, label), []).append(a)
            if pool not in ("union", "exposure") or (
                smoke and path != min(tasks.values())
            ):
                continue
            f = f.assign(
                length=pd.cut(
                    f.groupby(S)[S].transform("size"), [0, 5, 10, 50, 100, np.inf]
                )
            )
            for field in [
                "budget",
                "missing",
                "query_complexity",
                "user_activity",
                "item_popularity",
                "turns",
                "relaxed",
                "length",
            ]:
                for level, g in f.groupby(field, observed=True, dropna=False):
                    if g.empty:
                        continue
                    v, _ = measure(g, p, buy)
                    for label, seed in aliases:
                        slices.append(
                            dict(
                                model=label,
                                seed=seed,
                                pool=pool,
                                field=field,
                                level=str(level),
                                descriptive_only=v["mixed"] < 30,
                                **v,
                            )
                        )
    table = pd.DataFrame(rows)
    for prefix, name in zip("DEF", ["a_scaling", "b_objectives", "c_ablation"]):
        table[table.model.str.startswith(prefix)].to_csv(
            out / f"phase3_4{name}.csv", index=False
        )
    pd.DataFrame(cost).to_csv(out / "training_cost.csv", index=False)
    pd.DataFrame(slices).to_csv(out / "slice_analysis.csv", index=False)
    metrics = [
        "GAUC",
        "NDCG5",
        "NDCG10",
        "MRR10",
        "AUC",
        "CTCVR_GAUC",
        "LogLoss",
        "ECE",
        "Brier",
        "saturation",
    ]
    grouped = table.groupby(["pool", "model"])[metrics]
    summary = grouped.agg(["mean", "std", "min", "max"])
    summary.to_csv(out / "multiseed_results.csv")
    tests = comparisons(stats, winner, smoke)
    save(out / "bootstrap_results.json", tests)
    m = grouped.mean().loc["union"].GAUC
    plot(
        out,
        "scaling_curve.png",
        "Union CTR-GAUC by training exposures",
        ["40k", "200k", "1M", "3.46M"],
        {
            k: [m[f"D{j+i}"] for j in range(0, 8, 2)]
            for i, k in enumerate(["Base", "Agent"])
        },
    )
    plot(
        out,
        "feature_contribution.png",
        "Union CTR-GAUC contribution",
        ["Budget", "Constraints", "Intent", "Tools", "Confidence", "Missing"],
        {"Full minus ablation": [m.F1 - m[f"F{i}"] for i in range(2, 8)]},
    )
    lines = [
        "# Phase 3-4 探索性验证",
        "仅限原曝光抽样覆盖的请求，长请求更容易入选。复用训练期商品价格中位数、目录及 BGE，不能保证这些上游统计在内部验证切分时均已可得。仅采用真实曝光反馈。测试集已多次使用。",
        "验证集晋级目标为 " + read(out / "selected_objective.json")["winner"],
        "D 为四档规模，E 依次为 BCE、RankNet、Listwise、LambdaRank，每对先 Base 后 Agent。F0/F1 为基础与完整模型，F2 至 F7 依次移除预算、约束、意图、工具、置信度、价格缺失。消融仅表示条件边际贡献。",
        "![规模](scaling_curve.png)",
        "![贡献](feature_contribution.png)",
    ]
    for pool in ["union", "exposure", "B4", "Ours"]:
        lines += [
            "## " + pool,
            "|模型|" + "|".join(metrics) + "|",
            "|---" * (1 + len(metrics)) + "|",
        ]
        for k, row in grouped.mean().loc[pool].iterrows():
            lines.append("|" + k + "|" + "|".join(f"{v:.5f}" for v in row) + "|")
        for stage in "ABC":
            for k, v in tests[pool + "-" + stage].items():
                lines.append(
                    f"\n- {k} 的 GAUC 差值 {v['delta']:+.5f}，95% CI [{v['ci'][0]:.5f}, {v['ci'][1]:.5f}]，p={v['p']:.5f}，Holm={v.get('holm','主对比')}。"
                )
    lines += [
        "\n跨种子均值、标准差、最小和最大值见 multiseed_results.csv。切片见 slice_analysis.csv，有效请求不足30仅作描述。推理吞吐按2048行批量测量，含设备回传，不含召回与特征生成。"
    ]
    (out / "phase3_4_summary.md").write_text("\n".join(lines))
