"""Restore selected sessions without using feedback in sampling or intent extraction."""

from pathlib import Path
import time
import duckdb
import numpy as np
import pandas as pd
from unified_rerank import D, E, F, S, K, CFG, check, save, audit, pools, load_split
from robust_agent import PHASE2
from robust_features import pick
from robust_queue import hash_files, read
from prepare_collab_features import (
    BASE_SPARSE_COLS,
    BASE_DENSE_COLS,
    AGENT_SPARSE_COLS,
    AGENT_DENSE_COLS,
    compute_bge_sim,
    load_joined_df,
)

PREV = Path("../KuaiSearch-phase3-3/runs/phase3_3/full-v1")
MULTI = PREV / "multi.parquet"
SP = BASE_SPARSE_COLS + AGENT_SPARSE_COLS
DN = BASE_DENSE_COLS + AGENT_DENSE_COLS
Y = ["is_clicked", "is_purchased"]
LIMITS = [40000, 200000, 1000000, 3464297]


def restore(out, smoke):
    old = pd.read_parquet(D / "agent_subset_train.parquet")
    cut = old.time_index.quantile(0.9)
    req = old[[S, "user_id", "query", "time_index"]].drop_duplicates()
    multi = pd.read_parquet(MULTI)
    check(req[S].is_unique and multi[S].is_unique and len(req) == 35003, "request keys")
    match = req.merge(multi, on=[S, "user_id", "query"])
    check(
        len(match) == 35003
        and match.tool_turns.between(1, 3).all()
        and match.intent_json.notna().all(),
        "cache coverage",
    )
    con = duckdb.connect()
    con.execute("set threads=12")
    con.register("req", req)
    con.execute(
        """create temp table restored as select r.* exclude(recently_clicked_item_ids,recently_purchased_item_ids,user_statistical_features,target_item_statistical_features)
    from 'data/processed/rank_clean.parquet' r join req using(session_id) where split='train'"""
    )
    con.register("orig", old[K + Y])
    check(
        con.sql(
            "select count(*) from orig anti join restored using(user_id,session_id,target_item_id,is_clicked,is_purchased)"
        ).fetchone()[0]
        == 0,
        "original labels",
    )
    check(
        con.sql(
            """select count(*) from restored anti join req using(session_id,user_id,query,time_index)"""
        ).fetchone()[0]
        == 0,
        "session drift",
    )
    sessions = con.sql(
        """select session_id,min(time_index) t,min(query_complexity) query_complexity,min(user_activity) user_activity,count(*) n,count(distinct target_item_id) items,min(is_clicked)<>max(is_clicked) mixed,count(is_clicked)+count(is_purchased) labels from restored group by session_id order by session_id"""
    ).df()
    check(
        (sessions.n == sessions["items"]).all()
        and (sessions.labels == 2 * sessions.n).all(),
        "duplicate/null",
    )
    tr = sessions[sessions.t <= cut]
    va = sessions[sessions.t > cut]

    def summary(f):
        return [len(f), int(f.n.sum()), int(f.mixed.sum())]

    check(
        summary(tr) == [31513, 3464297, 22639] and summary(va) == [3490, 386962, 2521],
        "restoration",
    )
    check(
        va.t.max()
        < pd.read_parquet(
            D / "agent_subset_test_rank.parquet", columns=["time_index"]
        ).time_index.min(),
        "time overlap",
    )
    sets = [pick(tr, n) for n in LIMITS]
    for a, b in zip(sets, sets[1:]):
        check(a[S].tolist() == b[S].tolist()[: len(a)], "not nested")
    if smoke:
        sets = [pick(tr, n) for n in [1500, 2500, 4000, 6000]]
        va = pick(va, 8000)
    save(
        out / "dataset_reconstruction.json",
        dict(
            cut=cut,
            requests=35003,
            train=summary(tr),
            validation=summary(sessions[sessions.t > cut]),
            scales=list(map(summary, sets)),
            fields=["requests", "rows", "mixed"],
        ),
    )
    keep = pd.concat([sets[-1], va], ignore_index=True)
    keep["seq"] = np.arange(len(keep))
    keep["part"] = (keep.n.cumsum() - keep.n) // 800000
    con.register("selected", keep[[S, "seq", "part"]])
    paths = []
    for i, g in keep.groupby("part"):
        path = out / f"rows-{i}.parquet"
        if not path.exists():
            con.execute(
                f"""copy (select r.*,null::bigint[] recently_clicked_item_ids from restored r join selected using(session_id) where part={i} order by seq,target_item_id) to '{path}.tmp' (format parquet)"""
            )
            Path(str(path) + ".tmp").replace(path)
        ids = pd.read_parquet(path, columns=[S])[S]
        check(
            np.array_equal(ids, np.repeat(g[S].values, g.n.values.astype(int))),
            "incomplete session",
        )
        paths.append(path)
    con.close()
    return paths, [summary(f)[1] for f in sets]


def frame(path, ev):
    check(ev.exists(), "missing evidence")
    a = load_joined_df(D, path, ev)
    a["query_item_bge_sim"] = compute_bge_sim(
        a["query"].tolist(),
        a.target_item_id.values,
        D.parent / "indices",
        CFG["models"]["bge_ft_model"],
    )
    for key, col in zip(
        ["log_price", "log_fan", "log_follow"], ["price_yuan", "fan_num", "follow_num"]
    ):
        a[key] = np.log1p(a[col].astype("float32").clip(lower=0))
    a["log_item_imp"] = a["item_hist_ctr"] = 0.0
    check(
        np.isfinite(a[DN].values).all() and a[Y].isin([0, 1]).all().all(),
        "bad feature or label",
    )
    return a[SP + DN + [S] + Y]


def build(out, smoke, status):
    from tools import CatalogBackend
    from extract_intent_features import extract_split

    paths, counts = restore(out, smoke)
    backend = None
    t = time.time()
    ref = pd.read_parquet(PREV / "agent_item_evidence_original.parquet").set_index(
        K[1:], verify_integrity=True
    )
    frames = []
    overlap = 0
    hashes = {}
    for i, path in enumerate(paths):
        name = f"shard{i}"
        ev = out / f"agent_item_evidence_{name}.parquet"
        cache = out / f"{name}.parquet"
        stamp = out / f"{name}.json"
        if not stamp.exists():
            if backend is None:
                backend = CatalogBackend(PHASE2, load_retrievers=False)
            extract_split(name, path, PHASE2, backend, out, reuse_test_candidates=MULTI)
            a = frame(path, ev)
            a.to_parquet(cache, index=False)
            save(stamp, dict(sha=hash_files([path, ev, cache])))
        else:
            check(read(stamp)["sha"] == hash_files([path, ev, cache]), "invalid shard")
            a = pd.read_parquet(cache)
        hashes[name] = read(stamp)["sha"]
        frames.append(a)
        b = pd.read_parquet(ev).set_index(K[1:], verify_integrity=True)
        common = ref.index.intersection(b.index)
        overlap += len(common)
        for c in ref:
            u, v = ref.loc[common, c], b.loc[common, c]
            if c == "agent_relevance_conf":
                np.testing.assert_allclose(u, v, atol=0.003)
            else:
                np.testing.assert_array_equal(u.values, v.values)
        status(
            "features",
            shards=i + 1,
            total=len(paths),
            eta_seconds=(time.time() - t) * (len(paths) - i - 1) / (i + 1),
        )
    check(overlap > 0 and (smoke or overlap == 40000), "overlap")
    save(
        out / "feature_cache_audit.json",
        dict(
            hashes=hashes,
            overlap=overlap,
            columns=list(ref.columns),
            confidence_atol=0.003,
            cache_hits=35003,
            price="exposure price and train catalog median",
            masked=["log_item_imp", "item_hist_ctr"],
        ),
    )
    del backend
    r = audit({s: load_split(F, s) for s in ["train", "val", "test"]})
    joined = pools(r, out)
    check(r[K].equals(joined[K]), "test order")
    tev = E / "agent_item_evidence_test.parquet"
    test = frame(D / "agent_subset_test_rank.parquet", tev)
    check(np.array_equal(test[K + Y], r[K + Y]), "test labels")
    joined["missing"] = test.price_missing_mask
    joined["budget"] = test.has_explicit_budget
    joined["turns"] = test.tool_turns_id
    joined["relaxed"] = test.relax_level_id > 0
    return pd.concat(frames, ignore_index=True), counts, test, joined


def encode(data, counts, test, i):
    train = data.iloc[: counts[i]]
    val = data.iloc[counts[-1] :]
    frames = [train, val, test]
    sizes = {}
    sparse = [np.empty((len(f), len(SP)), np.int32) for f in frames]
    for j, c in enumerate(SP):
        freq = (
            1
            if c in AGENT_SPARSE_COLS + ["search_entrance", "gender", "age_bucket"]
            else 2
        )
        count = train[c].value_counts()
        vocab = count[count >= freq].index.sort_values()
        sizes[c] = len(vocab) + 1
        for f, x in zip(frames, sparse):
            x[:, j] = vocab.get_indexer(f[c]) + 1
    mu = train[DN].mean().astype(float)
    sd = train[DN].astype(float).std(ddof=0)
    sd[sd < 1e-6] = 1.0
    mu["price_missing_mask"] = 0.0
    sd["price_missing_mask"] = 1.0
    dense = [((f[DN] - mu) / sd).to_numpy(np.float32) for f in frames]
    check(all(np.isfinite(x).all() for x in dense), "nonfinite encoding")
    return frames, sizes, sparse, dense
