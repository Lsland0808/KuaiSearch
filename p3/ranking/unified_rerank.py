"""Phase 3-2. Run from repo root; all writes confined to a versioned run."""

import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch, yaml
from scipy.stats import rankdata

sys.path.insert(0, "p3/retrieval")
from eval_bm25 import load_test_sessions
from eval_hybrid import rrf_fuse, apply_price_rule_filter
from train_collab_ranking import load_split, run_ple_variant, run_fuxictr_variant
from metrics import compute_ece, compute_gauc
from sklearn.metrics import log_loss

D = Path("data/processed")
F = D / "collab_features"
E = D / "agent_outputs"
K = ["user_id", "session_id", "target_item_id"]
S = "session_id"
BASE = "tier3"
FULL = "tier4_full"
DROP = ["tier4_wo_" + x for x in ("budget", "three_state", "intent_tags")]
CFG = yaml.safe_load(Path("p3/configs/phase3.yaml").read_text())
META = json.loads((F / "meta.json").read_text())
SEEDS = [42, 2026, 3407]


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item(),
        )
    )
    tmp.replace(path)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(x):
    frames = []
    for split in ["train", "test"]:
        a = pd.read_parquet(
            D
            / (
                "agent_subset_train.parquet"
                if split == "train"
                else "agent_subset_test_rank.parquet"
            )
        )
        ev = pd.read_parquet(E / f"agent_item_evidence_{split}.parquet")
        check(a[K[1:]].equals(ev[K[1:]].astype(a[K[1:]].dtypes)), "evidence " + split)
        check(a.groupby(S).user_id.nunique().max() == 1, "ambiguous session")
        frames.append(a)
    t, r = frames
    check(t.time_index.max() < r.time_index.min(), "split chronology")
    check(
        not r.duplicated(K).any() and not r[K].isna().any().any(), "duplicate/null keys"
    )
    cut = t.time_index.quantile(1 - CFG["ranking"]["val_ratio"])
    tr = t[t.time_index <= cut]
    for name, f in [("train", tr), ("val", t[t.time_index > cut]), ("test", r)]:
        z = x[name]
        for col, field in [
            (S, S),
            ("is_clicked", "y_click"),
            ("is_purchased", "y_buy"),
        ]:
            check(np.array_equal(f[col], z[field]) and f[col].notna().all(), name + col)
        for j, key in enumerate([K[0], K[2]]):
            ids, cnt = np.unique(tr[key], return_counts=True)
            mp = dict(zip(ids[cnt >= 2], range(1, len(ids) + 1)))
            check(
                np.array_equal(f[key].map(mp).fillna(0), z["sparse"][:, j]), name + key
            )
        check(np.isfinite(z["dense"]).all(), "nonfinite features")
        for label in ["y_click", "y_buy"]:
            check(np.isin(z[label], [0, 1]).all(), label)
    check(len(r) == 118532 and r[S].nunique() == 4000, "exposure count")
    return r[
        K
        + [
            "query_complexity",
            "user_activity",
            "item_popularity",
            "price_completeness",
            "is_clicked",
            "is_purchased",
        ]
    ].copy()


def pools(r, out):
    a = pd.read_parquet(E / "agent_test_candidates_4k.parquet").set_index(
        S, verify_integrity=True
    )
    df, pos, sub = load_test_sessions(D)
    b, c = [
        np.load(D.parent / "indices" / f"cache_{n}_test_top100.npy")
        for n in ["bm25", "bge_ft"]
    ]
    check(len(df) == len(b) == len(c) and sub.sum() == 2052, "retrieval alignment")
    prices = (
        pd.read_parquet(
            D / "items_enriched.parquet", columns=["item_id", "price_median_yuan"]
        )
        .set_index("item_id")
        .price_median_yuan.to_dict()
    )
    rows = []
    rec = []
    for i in np.where(sub)[0]:
        q = df.iloc[i]
        sid = q.session_id
        agent = a.loc[sid]
        check(q.user_id == agent.user_id and q.query == agent.query, "query mismatch")
        B = apply_price_rule_filter(
            rrf_fuse(b[i], c[i], 60, 0.35, 0.65), q.query, prices
        )[:50]
        O = list(agent.candidate_item_ids)
        check(
            len(set(B)) == len(B) and len(set(O)) == len(O) <= 50,
            "duplicate candidates",
        )
        br = {v: j for j, v in enumerate(B, 1)}
        ar = {v: j for j, v in enumerate(O, 1)}
        union = sorted(set(B) | set(O))
        for v in union:
            rows.append(
                (
                    q.user_id,
                    sid,
                    v,
                    br.get(v),
                    ar.get(v),
                    len(set(B) & set(O)) / len(union),
                )
            )
        for name, L in [("B4", B), ("Ours", O)]:
            rec.append(
                [
                    sid,
                    q.query_complexity,
                    name,
                    len(pos[i] & set(L[:10])) / len(pos[i]),
                    len(pos[i] & set(L)) / len(pos[i]),
                    int(bool(pos[i] & set(L))),
                ]
            )
    rec = pd.DataFrame(rec, columns=[S, "complexity", "source", "R10", "R50", "HR50"])
    agg = rec.groupby("source")[["R10", "R50", "HR50"]].mean()
    check(np.allclose(agg.R50, [0.2111, 0.2103], atol=0.00005), str(agg))
    rec.to_csv(out / "recall.csv", index=False)
    m = pd.DataFrame(rows, columns=K + ["b", "o", "jaccard"]).merge(
        r, on=K, how="left", validate="1:1"
    )
    m.to_parquet(out / "candidate_manifest.parquet", index=False)
    stats = {}
    for name, g in [("B4", m[m.b.notna()]), ("Ours", m[m.o.notna()]), ("union", m)]:
        v = g.groupby(S).is_clicked
        stats[name] = dict(
            candidates=len(g),
            exposures=g.is_clicked.count(),
            coverage=g.is_clicked.notna().mean(),
            matched=(v.count() > 0).sum(),
            mixed=(v.nunique() == 2).sum(),
            ge10=(v.count() >= 10).sum(),
        )
    check([stats[k]["mixed"] for k in stats] == [507, 508, 588], str(stats))
    report = dict(
        recall=agg.to_dict("index"), coverage=stats, requests=2052, all_requests=4000
    )
    save(out / "candidate_audit.json", report)
    print(report)
    return r.merge(
        m[K + ["b", "o", "jaccard"]], on=K, how="left", validate="1:1", sort=False
    )


def fit(out, x, seed, family, variant, legacy=False, smoke=False):
    folder = out / ("legacy" if legacy else str(seed))
    tag = family.lower() + "_" + variant
    marker = folder / (tag + ".json")
    path = folder / (tag + "_ctr.npy")
    if not marker.exists():
        print("running", folder, tag)
        cfg = dict(
            CFG,
            seed=seed,
            paths=dict(
                CFG["paths"], checkpoints_dir=str(folder), collab_pred_dir=str(folder)
            ),
        )
        latency = {}

        def bench(predict, test):
            batch = {k: v[:50] for k, v in test.items()}
            times = []
            for _ in range(35):
                start = time.perf_counter()
                predict(batch, 50)
                times.append((time.perf_counter() - start) * 1000)
            latency.update(
                p50_ms=np.median(times[5:]),
                p95_ms=np.percentile(times[5:], 95),
                qps=1000 / np.mean(times[5:]),
            )

        func, args = (
            (run_ple_variant, [])
            if family == "PLE"
            else (run_fuxictr_variant, [family])
        )
        kwargs = dict(
            replay_path=(
                Path("../KuaiSearch/checkpoints/phase3") / (tag + "_best.pt")
                if legacy
                else None
            ),
            benchmark=bench,
        )
        func(
            *args,
            variant,
            cfg,
            META,
            x["train"],
            x["val"],
            x["test"],
            torch.device("cuda:0"),
            epochs_override=int(smoke),
            **kwargs,
        )
        save(marker, dict(tag=tag, seed=seed, legacy=legacy, **latency))
    scores = np.load(path)
    check(np.isfinite(scores).all() and len(scores) == len(x["test"][S]), tag)
    if legacy:
        np.testing.assert_allclose(
            scores, np.load(D / "collab_preds" / path.name), atol=2e-6, rtol=1e-5
        )
        z = x["test"]
        g = compute_gauc(z["y_click"], scores, z[S])
        check(
            abs(g - ({BASE: 0.5168, FULL: 0.5217}[variant])) < 0.00005,
            "replay " + str(g),
        )
        print("replay verified", tag, g)
    buy = np.load(folder / (tag + "_ctcvr.npy")) if family == "PLE" else None
    if buy is not None:
        check(
            np.isfinite(buy).all() and len(buy) == len(scores), "purchase predictions"
        )
    return scores, buy, json.loads(marker.read_text())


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


def analyze(r, out, models, smoke):
    rows = []
    slices = []
    stats = {}
    pairs = {}
    u = r[r.jaccard.notna()].copy()
    u["overlap"] = np.where(u.jaccard >= 0.5, "high", "low")
    sizes = u.groupby(S).size()
    counts = (
        pd.read_parquet(out / "candidate_manifest.parquet", columns=[S])
        .groupby(S)
        .size()
    )
    u["coverage"] = u[S].map((sizes / counts >= 0.1).map({True: "high", False: "low"}))

    def add(pool, f, key, label, seed=42):
        raw = key in ("b", "o")
        if raw:
            p, y = -f[key].to_numpy(), None
        else:
            p, y = models[seed, key]
            p = p[f.index]
            y = None if y is None else y[f.index]
        metric, per = evaluate(f, p, y, raw)
        stats[pool, label, seed] = per
        rows.append(dict(pool=pool, model=label, seed=seed, **metric))

    def pair(name, p, l, h, seed=42):
        pairs[name] = (stats[p, l, seed], stats[p, h, seed])

    for j, col in enumerate(["b", "o"]):
        f = u[u[col].notna()]
        for offset, key in enumerate([col, "PLE_" + BASE, "PLE_" + FULL]):
            add(col, f, key, "A" + str(j * 3 + offset))
        for i in [1, 2]:
            h = 3 * j + i
            pair(f"A{h}-A{h-1}", col, f"A{h}", f"A{h-1}")
    for i, family in enumerate(["DIN", "DCNv2"]):
        for j, v in enumerate([BASE, FULL]):
            add("union", u, family + "_" + v, "B" + str(i * 2 + j))
        pair(family, "union", "B" + str(2 * i + 1), "B" + str(2 * i))
    for i, v in enumerate(DROP):
        add("union", u, "PLE_" + v, "C" + str(i + 2))
    seeds = [42] if smoke else SEEDS
    for pool, f in [("union", u), ("exposure", r)]:
        for seed in seeds:
            for v, label in [(BASE, "B4-P"), (FULL, "B5-P")]:
                add(pool, f, "PLE_" + v, label, seed)
            pair(pool + str(seed), pool, "B5-P", "B4-P", seed)
        means = []
        for label in ["B5-P", "B4-P"]:
            frames = [stats[pool, label, k] for k in seeds]
            means.append(
                frames[0].assign(
                    auc=pd.concat([z.auc for z in frames], axis=1).mean(axis=1)
                )
            )
        pairs["primary" if pool == "union" else "exposure_mean"] = tuple(means)
        for field in [
            "query_complexity",
            "user_activity",
            "price_completeness",
            "item_popularity",
        ] + (["overlap", "coverage"] if pool == "union" else []):
            for level, g in f.groupby(field, dropna=False):
                part = []
                for v in [BASE, FULL]:
                    per = []
                    for seed in seeds:
                        score = models[seed, "PLE_" + v][0][g.index]
                        info, a = evaluate(g, score)
                        slices.append(
                            dict(
                                pool=pool,
                                field=field,
                                level=level,
                                seed=seed,
                                variant=v,
                                **info,
                            )
                        )
                        per.append(a.auc)
                    part.append(a.assign(auc=pd.concat(per, axis=1).mean(axis=1)))
                pairs[f"{pool}/{field}/{level}"] = tuple(part[::-1])
    for i in range(2, 5):
        pair(f"full-C{i}", "union", "B5-P", "C" + str(i))
    for p, f in [("union", u), ("b", u[u.b.notna()]), ("o", u[u.o.notna()])]:
        g = f[f.groupby(S)[S].transform("size") >= 10]
        for v in [BASE, FULL]:
            add(p + "_ge10", g, "PLE_" + v, v)
    common = stats["b", "A1", 42].index.intersection(stats["o", "A5", 42].index)
    for col, label, key in [("b", "A1", BASE), ("o", "A5", FULL)]:
        add("common", u[u[col].notna() & u[S].isin(common)], "PLE_" + key, label)
    table = pd.DataFrame(rows)
    table.to_csv(out / "rerank_results.csv", index=False)
    abl = table[
        (table.pool == "union")
        & (table.seed == 42)
        & table.model.isin(["B4-P", "B5-P", "C2", "C3", "C4"])
    ].copy()
    abl["model"] = abl.model.replace({"B4-P": "C0", "B5-P": "C1"})
    abl.to_csv(out / "ablation_results.csv", index=False)
    pd.DataFrame(slices).to_csv(out / "slice_results.csv", index=False)
    m = table[table.model.isin(["B4-P", "B5-P"])].pivot(
        index=["pool", "seed"], columns="model", values="GAUC"
    )
    m["delta"] = m["B5-P"] - m["B4-P"]
    m.to_csv(out / "multiseed_results.csv")
    results = bootstrap(pairs, 100 if smoke else 10000)
    save(out / "bootstrap_results.json", results)
    main = results["primary"]
    lo, hi = main["ci"]
    verdict = "提升" if lo > 0 else "下降" if hi < 0 else "证据不足"
    summary = f"""# Phase 3-2 {'Smoke' if smoke else '正式评测'}

统一曝光并集上 PLE 加入 Agent 特征后，跨种子平均 CTR-GAUC 差值为 {main['delta']:+.6f}，95% CI [{lo:.6f}, {hi:.6f}]，双侧 p={main['p']:.5f}。结论为{verdict}。

## 跨种子 GAUC 均值及标准差

```
{m.groupby(level=0).agg(['mean','std']).to_string()}
```

## 候选覆盖与召回

```
{(out/'candidate_audit.json').read_text()}
```

## 精排结果

```
{table.to_string(index=False)}
```

仅对已曝光商品重排。4,000 条请求中 2,052 条有召回正反馈，统一并集仅 588 条可算点击 GAUC。曝光选择偏差限制外推。common 使用两侧均有曝光的请求，各侧候选与 GAUC 有效集可能不同。空正例请求的 NDCG/MRR 记零。点击 GAUC 按有效曝光数加权。并集重合率以 0.5、曝光覆盖率以 0.1 分组。推理计时为 50 行特征到预测，不含召回与 Agent。

历史回放单列。新训练将全训练期曝光量、商品 CTR 置零，沿用已有 BGE、历史序列与商品价格证据。复用的上游表示和价格未按训练请求逐时重建。详见 bootstrap_results.json 的配对检验与 Holm 校正、slice_results.csv 和 ablation_results.csv。
"""
    (out / "phase3_2_summary.md").write_text(summary)
    print("primary", main)


def main(out, smoke, replay=False):
    out.mkdir(parents=True, exist_ok=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    files = [
        *F.glob("*/*.npy"),
        F / "meta.json",
        *D.glob("agent_subset*.parquet"),
        *E.glob("*.parquet"),
        D / "items_enriched.parquet",
        D / "recall_clean.parquet",
        *(D.parent / "indices").glob("*test_top100.npy"),
        *Path("../KuaiSearch/checkpoints/phase3").glob("ple_*best.pt"),
    ]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
    manifest = dict(revision=rev, inputs=digest.hexdigest(), smoke=smoke)
    source = out
    if replay:
        source = out.parent / "full-v1"
        old = json.loads((source / "status.json").read_text())
        check(
            not smoke
            and old["stage"] == "complete"
            and old["inputs"] == manifest["inputs"]
            and old["revision"].startswith("ac7789b"),
            "unexpected replay source",
        )
        manifest["source_revision"] = old["revision"]
        for seed in SEEDS:
            for family in ["ple", "din", "dcnv2"] if seed == 42 else ["ple"]:
                for variant in [BASE, FULL] + (
                    DROP if family == "ple" and seed == 42 else []
                ):
                    check(
                        (source / str(seed) / f"{family}_{variant}.json").exists(),
                        "missing model",
                    )
        for v in [BASE, FULL]:
            check((source / "legacy" / f"ple_{v}.json").exists(), "missing replay")
    file = out / "manifest.json"
    if file.exists():
        check(json.loads(file.read_text()) == manifest, "inputs changed: use fresh tag")
    save(file, manifest)
    print("audit", manifest)
    x = {s: load_split(F, s) for s in ["train", "val", "test"]}
    r = audit(x)
    joined = pools(r, out)
    check(r[K].equals(joined[K]), "join order")
    latency = []
    models = {}
    for v in [BASE, FULL]:
        _, _, timing = fit(source, x, 42, "PLE", v, legacy=True)
        latency.append(timing)
    for z in x.values():
        for col in ["log_item_imp", "item_hist_ctr"]:
            z["dense"][:, META["all_dense_cols"].index(col)] = 0
    if smoke:
        x["train"] = {k: v[:2048] for k, v in x["train"].items()}
    for seed in [42] if smoke else SEEDS:
        for family in ["PLE", "DIN", "DCNv2"] if seed == 42 else ["PLE"]:
            for variant in [BASE, FULL] + (
                DROP if family == "PLE" and seed == 42 else []
            ):
                state = dict(
                    stage="replay" if replay else "training",
                    seed=seed,
                    family=family,
                    variant=variant,
                )
                save(out / "status.json", state)
                p, y, t = fit(source, x, seed, family, variant, smoke=smoke)
                latency.append(t)
                models[seed, family + "_" + variant] = p, y
    pd.DataFrame(latency).to_csv(out / "latency_results.csv", index=False)
    save(out / "status.json", dict(stage="evaluation"))
    analyze(joined, out, models, smoke)
    save(out / "status.json", dict(stage="complete", **manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--replay-v1", action="store_true")
    args = parser.parse_args()
    out = Path("runs/phase3_2") / (("smoke-" if args.smoke else "full-") + args.tag)
    try:
        main(out, args.smoke, args.replay_v1)
    except Exception as error:
        if out.exists():
            save(out / "failure.json", dict(error=str(error)))
        raise
