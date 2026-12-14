"""One locked evaluation per distinct harness. Reuse identical model inputs."""

import numpy as np
import pandas as pd
from engine import (
    DATA,
    execute,
    features,
    link,
    prepare,
    rank,
    stats,
)
from evolve import bloat
from gates import holm, paired, utility
from metrics import evaluate_binary_predictions, evaluate_by_slices
from rsi_common import config, digest, locked_versions, read, save


def retrain(rt, h, test, df):
    d = test.parent / "retrained"
    d.mkdir(exist_ok=True)
    link(
        test / "agent_item_evidence_test.parquet",
        d / "agent_item_evidence_test.parquet",
    )
    ev = d / "agent_item_evidence_train.parquet"
    # Training-side extraction only consumes the intent prompt.
    if not h["intent"]:
        link(DATA / "agent_outputs/agent_item_evidence_train.parquet", ev)
    else:
        tr = rt.root / "train" / digest(h["intent"])
        tr.mkdir(parents=True, exist_ok=True)
        if not (tr / "done").exists():
            rt.apply(h)
            features.extract_split(
                "train", DATA / "agent_subset_train.parquet", rt.c, rt.backend, tr
            )
            (tr / "done").touch()
        link(tr / ev.name, ev)
    cfg = prepare(d, DATA / "agent_subset_test_rank.parquet", ev)
    if not (d / "phase3_ple_collab.json").exists():
        execute("ranking/train_collab_ranking", cfg, d)
    te = rank.load_split(d / "mat", "test")
    pred = np.load(d / "ple_tier4_full_ctr.npy")
    scores = stats(te, pred).reindex(df.index)
    assert scores.W.equals(df.W)
    return df.assign(G=scores.G, N=scores.N), d


def route(d, test, df):
    cfg = config(4)
    dest = d / "router"
    dest.mkdir(exist_ok=True)
    for file in ["ple_tier3_ctr.npy", "ple_tier4_full_ctr.npy"]:
        link(d / file, dest / file)
    link(test / "requests.parquet", dest / "agent_test_candidates_4k.parquet")
    cfg["paths"].update(
        agent_out_dir=str(dest),
        collab_feat_dir=str(d / "mat"),
        collab_pred_dir=str(dest),
        reports_dir=str(dest),
    )
    cfg["router"].update(
        slow_path_default_ms=float(df.ms.mean()),
        slow_path_default_tokens=float(df.tokens.mean()),
    )
    if not (dest / "pareto_curve.csv").exists():
        execute("eval/complexity_router", cfg, dest)
    # Report the grid, never use the legacy post-hoc recommended threshold.
    return pd.read_csv(dest / "pareto_curve.csv").to_dict("records")


def summary(df):
    cols = [
        "ok",
        "empty",
        "turns",
        "tokens",
        "ms",
        "R10",
        "R50",
        "HR10",
        "HR50",
        "S",
        "strict",
        "unknown",
    ]
    return dict(
        n=len(df),
        positive=int(df.R50.count()),
        constrained=int(df.S.count()),
        **df[cols].mean().to_dict(),
    )


def ranking(d, predfile):
    te = rank.load_split(d / "mat", "test")
    y, sid = te["y_click"], te["session_id"]
    p = np.load(d / predfile)
    sl = {
        key: np.load(d / f"mat/test/slice_{key}.npy")
        for key in [
            "query_complexity",
            "user_activity",
            "item_popularity",
            "price_completeness",
        ]
    }
    return dict(
        overall=evaluate_binary_predictions(y, p, sid),
        ndcg=rank.compute_ndcg_at_k(y, p, sid, k=10),
        slices=evaluate_by_slices(y, p, sid, sl),
    )


def report(rt, versions):
    root = rt.root
    if versions != locked_versions(root, rt.conf):
        raise PermissionError("Report must match frozen groups")
    groups, rows, trained = {}, {}, {}
    for group, h in versions.items():
        save(root / "status.json", dict(stage="final", group=group))
        print("LOCKED evaluation", group)
        test = root / "cache" / digest(h) / "test"
        df = rows[group] = rt.score(h, "test")
        stress = rt.score(h, "stress")
        assert (
            len(df) == 4000
            and df.R50.count() == 2052
            and len(stress) == 500
            and len(np.load(test / "frozen.npy")) == 118532
        )
        out = groups[group] = dict(
            front=summary(df),
            stress=summary(stress),
            frozen=ranking(test, "frozen.npy"),
            scores=utility(df, rows["static"], bloat(h), slice(None)),
        )
        if group in ("static", "naive", "rrsi"):
            trained[group], d = retrain(rt, h, test, df)
            out["retrained"] = ranking(d, "ple_tier4_full_ctr.npy")
            out["multi"] = read(d / "phase3_ple_collab.json")["PLE"]["tier4_full"]
            out["ctr_models"] = {
                k: v["tier4_full"]
                for k, v in read(d / "phase3_fuxictr_collab.json").items()
            }
            if group != "naive":
                out["router_proxy"] = route(d, test, df)
        save(root / "results.json", groups)
    tests = {}
    for key, metric, ctrl, frames in [
        ("H5a", "R", "static", rows),
        ("H5b", "G", "static", trained),
        ("H5c", "U", "naive", rows),
    ]:
        a, b = frames["rrsi"], frames[ctrl]
        data = paired(
            a,
            b,
            frames["static"],
            bloat(versions["rrsi"]),
            bloat(versions[ctrl]),
            rt.conf["bootstrap"],
        )
        delta = (
            utility(a, frames["static"], bloat(versions["rrsi"]), slice(None))[metric]
            - utility(b, frames["static"], bloat(versions[ctrl]), slice(None))[metric]
        )
        tests[key] = dict(metric=metric, delta=delta, **data[metric])
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k, v in tests.items():
        v.update(adjusted=adj[k], supported=bool(adj[k] < 0.05 and v["delta"] > 0))
    a = groups["rrsi"]["front"]
    tests["H5a"]["supported"] &= (
        a["S"] >= groups["static"]["front"]["S"] - 0.005 and a["empty"] < 0.02
    )
    tests["H5c"]["supported"] &= (
        groups["rrsi"]["scores"]["C"] <= groups["naive"]["scores"]["C"]
    )
    save(root / "tier5_bootstrap.json", tests)
    lines = [
        "# Phase 5 RRSI-lite",
        "",
        "Frozen PLE on logged exposures. Stress-500 reported separately. Batch ms/query, no online latency claims.",
        "",
        "| Group | R50 | CSR | Stress R50 | Frozen G | Retrained G | Tokens | ms | U |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in groups.items():
        f = v["front"]
        g = v.get("retrained", {}).get("overall", {}).get("GAUC", "-")
        lines.append(
            f"| {k} | {f['R50']:.5f} | {f['S']:.5f} | {v['stress']['R50']:.5f} | {v['scores']['G']:.5f} | {g} | {f['tokens']:.1f} | {f['ms']:.1f} | {v['scores']['U']:.5f} |"
        )
    for k, v in tests.items():
        lines.append(
            f"\n{k} {v['metric']} delta={v['delta']:.6f}, CI={v['ci']}, Holm p={v['adjusted']:.4f}, supported={v['supported']}"
        )
    lines += ["", "## Evolution and example edits", ""]
    curves = {}
    for k in rt.conf["groups"]:
        hist = read(root / k / "history.json")
        curves[k] = [
            {name: v for name, v in r.items() if name not in ["trials", "diagnostics"]}
            for r in hist
        ]
        edits = [x for r in hist for x in r["trials"]]
        c = read(root / k / "coverage.json")
        lines.append(
            f"- {k} stopped ({c['stop']}), accepted {c['accepted']}/{c['evaluated']} ({c['acceptance_rate']:.1%}), "
            f"unique {c['unique']}, Qwen duplicates {c['duplicates']}/{c['raw_qwen']}, "
            f"refills {c['refills']}, sources {c['sources']}, field coverage {c['field_coverage']}"
        )
        if k == "rrsi":
            for x in sorted(edits, key=lambda e: e["reason"] != "accepted")[:5]:
                lines.append(f"  - {x['changes']} → {x['reason']} {x.get('delta', {})}")
    save(root / "evolution_curve.json", curves)
    (root / "phase5_rsi_summary.md").write_text("\n".join(lines) + "\n")
    save(root / "status.json", dict(stage="complete"))
