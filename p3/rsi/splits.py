"""Select complete train sessions without inspecting holdout labels."""

import hashlib
from pathlib import Path

import duckdb
import pandas as pd
from rsi_common import read, save

DATA = Path("data/processed")


def checksum(path):
    with path.open("rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(stream.read()).hexdigest()
        )


def verify_splits(out, cfg, smoke=False):
    info = read(out / "audit.json")
    sizes = cfg["smoke_sizes" if smoke else "split_sizes"]
    for name, n in sizes.items():
        if info[name]["n"] != n:
            raise ValueError(f"Unexpected {name} size")
    required = {
        "guard.parquet",
        "evolve.parquet",
        "synthetic.parquet",
        "guard_rank.parquet",
        "evolve_rank.parquet",
    }
    if (
        set(info["files"]) != required
        or not info["intersections"]
        or any(info["intersections"].values())
    ):
        raise ValueError("Incomplete or overlapping splits")
    for name, expected in info["files"].items():
        if checksum(out / name) != expected:
            raise ValueError(f"Split changed: {name}")


def id_hash(sample):
    return hashlib.sha256(sample.session_id.values.tobytes()).hexdigest()


def split(out, cfg, smoke=False):
    out.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(config={"threads": 8})
    for name in [
        "recall_clean",
        "rank_clean",
        "agent_subset_train",
        "agent_subset_test_sessions",
    ]:
        db.execute(
            f"CREATE VIEW {name} AS SELECT {'user_id,session_id' if name.startswith('agent_subset') else '*'} FROM '{DATA}/{name}.parquet'"
        )
    base = db.sql(
        """
        WITH blocked AS (
          SELECT user_id,session_id FROM agent_subset_train
          UNION ALL SELECT user_id,session_id FROM agent_subset_test_sessions
        ), eligible AS (
          SELECT * FROM recall_clean
          WHERE split='train' AND query IS NOT NULL AND length(trim(query))>0
          AND user_id NOT IN (SELECT user_id FROM blocked)
          AND session_id NOT IN (SELECT session_id FROM blocked)
        ), sessions AS (
          SELECT user_id,session_id, min(user_activity) activity,
                 max(is_clicked) > min(is_clicked) both_labels
          FROM rank_clean WHERE split='train' GROUP BY ALL
        )
        SELECT * FROM eligible JOIN sessions USING(user_id,session_id)
        QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY hash(session_id,42))=1
        ORDER BY hash(user_id,42)
    """
    ).df()
    print("eligible users:", len(base))
    if not base.session_id.is_unique:
        raise ValueError("Ambiguous training sessions")
    sizes = cfg["smoke_sizes" if smoke else "split_sizes"]
    excluded = {
        name: db.sql(f"SELECT user_id, session_id FROM {name}").df()
        for name in ["agent_subset_train", "agent_subset_test_sessions"]
    }
    summary = {"eligible": len(base), "intersections": {}}
    fixed = {}
    if not smoke:
        previous = Path(cfg["v1_splits"])
        audit = read(previous / "audit.json")
        for name, n in [("guard", 500), ("evolve", 600), ("synthetic", 200)]:
            frame = pd.read_parquet(previous / f"{name}.parquet")
            if (
                len(frame) != n
                or id_hash(frame) != audit[name]["ids"]
                or not frame.user_id.is_unique
                or not frame.session_id.is_unique
            ):
                raise ValueError(f"Invalid v1 split: {name}")
            if (
                len(
                    base.merge(
                        frame[["user_id", "session_id"]], on=["user_id", "session_id"]
                    )
                )
                != n
            ):
                raise ValueError(f"v1 {name} outside eligible training pool")
            base = base[~base.user_id.isin(frame.user_id)]
            if name == "guard":
                excluded["v1_guard"] = frame
                summary["v1_guard_ids"] = id_hash(frame)
            else:
                fixed[name] = frame
    for name in ["guard", "evolve", "synthetic"]:
        n = sizes[name]
        if name in fixed:
            sample = fixed[name]
        else:
            pool = base
            if name == "synthetic":
                pool = base[
                    base.clicked_item_ids.map(lambda x: x is not None and len(x) > 0)
                ]
            strata = pool.groupby(["activity", "query_complexity"], dropna=False)
            pos = (strata.cumcount() + 0.5) / strata.user_id.transform("size")
            sample = pool.loc[pos.sort_values(kind="stable").index[:n]].sample(
                frac=1, random_state=cfg["seed"]
            )
            base = base.drop(index=sample.index)
            sample = sample.reset_index(drop=True)
        if (
            len(sample) != n
            or not sample.user_id.is_unique
            or not sample.session_id.is_unique
        ):
            raise ValueError(f"Insufficient unique {name} sessions: {len(sample)}/{n}")
        for other, frame in excluded.items():
            for key in ["user_id", "session_id"]:
                overlap = int(sample[key].isin(frame[key]).sum())
                summary["intersections"][f"{name}/{other}/{key}"] = overlap
                if overlap:
                    raise ValueError(f"Overlap {name}/{other}/{key}: {overlap}")
        excluded[name] = sample
        if name == "synthetic" and name not in fixed:
            db.register("src", sample)
            sample = db.sql(
                f"""
                SELECT src.*, price_median_yuan,brand_name,category_level3_name
                FROM src LEFT JOIN '{DATA}/items_enriched.parquet'
                ON item_id=clicked_item_ids[1] ORDER BY session_id
            """
            ).df()

            def construct(r):
                high = (
                    round(1.25 * r.price_median_yuan) + 5
                    if pd.notna(r.price_median_yuan)
                    else 200
                )
                return (
                    f"{high}元以内 "
                    + (r.brand_name or "")
                    + " "
                    + r.query
                    + " "
                    + (r.category_level3_name or "")
                )

            sample["query"] = sample.apply(construct, axis=1)
            sample["query_complexity"] = "complex_multi_constraint"
        elif name != "synthetic":
            if not sample.both_labels.sum():
                raise ValueError(f"No mixed labels: {name}")
            db.register("ids", sample[["user_id", "session_id"]])
            db.execute(
                f"""COPY (SELECT r.* FROM rank_clean r JOIN ids USING(user_id,session_id)
                WHERE split='train' ORDER BY session_id,time_index,target_item_id)
                TO '{out}/{name}_rank.parquet' (FORMAT PARQUET)"""
            )
            db.unregister("ids")
        sample.to_parquet(out / f"{name}.parquet", index=False)
        summary[name] = dict(
            n=len(sample),
            mixed=int(sample.both_labels.sum()),
            positive=sum(
                bool(set(x if x is not None else []) | set(y if y is not None else []))
                for x, y in zip(sample.clicked_item_ids, sample.purchased_item_ids)
            ),
            strata=sample.groupby(["activity", "query_complexity"])
            .size()
            .rename(index=str)
            .to_string(),
            ids=id_hash(sample),
        )
    db.close()
    print("split audit", summary)
    summary["files"] = {p.name: checksum(p) for p in out.glob("*.parquet")}
    save(out / "audit.json", summary)
