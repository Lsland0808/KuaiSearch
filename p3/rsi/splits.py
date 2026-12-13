"""Select complete train sessions without inspecting holdout labels."""

from pathlib import Path
import json, hashlib
import duckdb
import pandas as pd

DATA = Path("data/processed")


def split(out, smoke=False):
    out.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect(config={"threads": 8})
    for name in [
        "recall_clean",
        "rank_clean",
        "agent_subset_train",
        "agent_subset_test_sessions",
    ]:
        db.execute(
            f"CREATE VIEW {name} AS SELECT * FROM 'data/processed/{name}.parquet'"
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
    assert base.session_id.is_unique
    sizes = [50, 80, 20] if smoke else [500, 600, 200]
    seen = set()
    summary = {}
    for name, n in zip(["guard", "evolve", "synthetic"], sizes):
        pool = base
        if name == "synthetic":
            pool = base[
                base.clicked_item_ids.map(lambda x: x is not None and len(x) > 0)
            ]
        strata = pool.groupby(["activity", "query_complexity"])
        # Systematic proportional allocation in randomized order within each stratum.
        pos = (strata.cumcount() + 0.5) / strata.user_id.transform("size")
        sample = pool.loc[pos.sort_values().index[:n]].sample(frac=1, random_state=42)
        assert len(sample) == n and not seen.intersection(sample.user_id)
        seen.update(sample.user_id)
        base = base.drop(index=sample.index)
        sample = sample.reset_index(drop=True)
        if name == "synthetic":
            db.register("src", sample)
            sample = db.sql(
                """
                SELECT src.*, price_median_yuan,brand_name,category_level3_name
                FROM src LEFT JOIN 'data/processed/items_enriched.parquet'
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
        else:
            assert sample.both_labels.sum() > 0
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
            ids=hashlib.sha256(sample.session_id.values.tobytes()).hexdigest(),
        )
    db.close()
    print("split audit", summary)
    (out / "audit.json").write_text(json.dumps(summary, indent=2))
