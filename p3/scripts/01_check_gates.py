#!/usr/bin/env python3
"""Phase 0 Gate Check (G1 & G2), Leak-Free Price Backfill, Diagnostic Slices, and Stratified Agent Subset."""
import argparse
import json
import time
from pathlib import Path
import duckdb
import yaml


COMPLEX_QUERY_REGEX = (
    r"(元|块|以内|以下|以上|左右|平价|便宜|高档|高端|性价比|预算|百元|几十|几百|[0-9]{2,}|"
    r"送礼|礼物|情侣|儿童|宝宝|老人|孕妇|学生|男士|女士|大码|显瘦|加绒|防水|防晒|纯棉|无糖|"
    r"套装|礼盒|便携|家用|商用|户外|跑步|通勤|广场舞|夏天|夏季|冬季|春秋|新款|洋气|轻奢)"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase0.yaml")
    args = parser.parse_args()

    t0 = time.time()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    proc_dir = Path(cfg["paths"]["processed_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    divisor = float(cfg["price"]["unit_divisor"])
    min_raw_price = float(cfg["price"]["min_valid_raw_price"])
    cold_max = int(cfg["slices"]["cold_start_max_hist_len"])
    tail_max = int(cfg["slices"]["tail_item_max_train_imp"])
    complex_min_len = int(cfg["slices"]["complex_query_min_len"])
    sub_train_n = int(cfg["agent_subset"]["train_exposures"])
    sub_test_sess_n = int(cfg["agent_subset"]["test_sessions"])

    con = duckdb.connect(database=":memory:")
    con.execute("SET threads = 20;")
    con.execute("SET memory_limit = '160GB';")
    con.execute("SET preserve_insertion_order = false;")

    print("[1/6] Loading KuaiSearch-Lite JSONL tables into DuckDB...")
    con.execute(f"""
        CREATE TABLE items_raw AS
        SELECT * FROM read_ndjson('{raw_dir}/items_lite/train.jsonl',
            columns={{
                item_id: 'BIGINT',
                item_title: 'VARCHAR',
                brand_id: 'BIGINT',
                brand_name: 'VARCHAR',
                seller_id: 'BIGINT',
                seller_name: 'VARCHAR',
                category_level1_id: 'BIGINT',
                category_level1_name: 'VARCHAR',
                category_level2_id: 'BIGINT',
                category_level2_name: 'VARCHAR',
                category_level3_id: 'BIGINT',
                category_level3_name: 'VARCHAR'
            }}
        );
    """)
    n_items = con.execute("SELECT COUNT(*), COUNT(DISTINCT item_id) FROM items_raw").fetchone()
    print(f"  items_lite: {n_items[0]:,} rows, {n_items[1]:,} unique item_ids ({time.time()-t0:.1f}s)")

    con.execute(f"""
        CREATE TABLE users_raw AS
        SELECT * FROM read_ndjson('{raw_dir}/users_lite/train.jsonl',
            columns={{
                user_id: 'BIGINT',
                gender: 'VARCHAR',
                age_bucket: 'VARCHAR',
                fre_country: 'VARCHAR',
                fre_province: 'VARCHAR',
                fre_city: 'VARCHAR'
            }}
        );
    """)
    con.execute(f"COPY users_raw TO '{proc_dir}/users_clean.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    con.execute(f"""
        CREATE TABLE recall_raw AS
        SELECT * FROM read_ndjson('{raw_dir}/recall_lite/train.jsonl',
            columns={{
                user_id: 'BIGINT',
                session_id: 'BIGINT',
                impressed_item_ids: 'BIGINT[]',
                clicked_item_ids: 'BIGINT[]',
                purchased_item_ids: 'BIGINT[]',
                time_index: 'BIGINT',
                query: 'VARCHAR',
                split: 'VARCHAR'
            }}
        );
    """)
    n_recall = con.execute("SELECT COUNT(*) FROM recall_raw").fetchone()[0]
    print(f"  recall_lite: {n_recall:,} sessions ({time.time()-t0:.1f}s)")

    con.execute(f"""
        CREATE TABLE rank_raw AS
        SELECT * FROM read_ndjson('{raw_dir}/rank_lite/train.jsonl',
            columns={{
                user_id: 'BIGINT',
                session_id: 'BIGINT',
                user_fan_number: 'BIGINT',
                user_follow_number: 'BIGINT',
                time_index: 'BIGINT',
                search_entrance: 'VARCHAR',
                recently_clicked_item_ids: 'BIGINT[]',
                recently_purchased_item_ids: 'BIGINT[]',
                query: 'VARCHAR',
                target_item_id: 'BIGINT',
                target_item_price: 'DOUBLE',
                is_clicked: 'TINYINT',
                is_purchased: 'TINYINT',
                user_statistical_features: 'VARCHAR',
                target_item_statistical_features: 'VARCHAR',
                split: 'VARCHAR'
            }}
        );
    """)
    n_rank = con.execute("SELECT COUNT(*) FROM rank_raw").fetchone()[0]
    print(f"  rank_lite: {n_rank:,} exposures ({time.time()-t0:.1f}s)")

    print("[2/6] Checking Gate G1 (Cross-table Join Coverage) & Gate G2 (Dual-label Consistency)...")
    con.execute("CREATE TABLE item_ids AS SELECT DISTINCT item_id FROM items_raw;")
    g1_stats = con.execute("""
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN i.item_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_rows
        FROM rank_raw r
        LEFT JOIN item_ids i ON r.target_item_id = i.item_id
    """).fetchone()
    g1_coverage = g1_stats[1] / g1_stats[0] if g1_stats[0] > 0 else 0.0
    g1_pass = g1_coverage >= float(cfg["gates"]["g1_min_join_coverage"])
    print(f"  G1 join coverage: {g1_stats[1]:,}/{g1_stats[0]:,} = {g1_coverage:.6f} (PASS={g1_pass})")

    g2_rows = con.execute("""
        SELECT
            split,
            COUNT(*) AS n_rows,
            COUNT(DISTINCT session_id) AS n_sessions,
            COUNT(DISTINCT user_id) AS n_users,
            MIN(time_index) AS min_time,
            MAX(time_index) AS max_time,
            SUM(CASE WHEN is_clicked = 1 THEN 1 ELSE 0 END) AS n_clicked,
            SUM(CASE WHEN is_purchased = 1 THEN 1 ELSE 0 END) AS n_purchased,
            SUM(CASE WHEN is_purchased = 1 AND is_clicked = 0 THEN 1 ELSE 0 END) AS n_anomaly
        FROM rank_raw
        GROUP BY split
        ORDER BY split
    """).fetchall()
    split_summary = {}
    total_anomaly = 0
    for row in g2_rows:
        sp, nr, ns, nu, tmin, tmax, nc, np_, na = row
        total_anomaly += na
        split_summary[sp] = {
            "rows": nr,
            "sessions": ns,
            "users": nu,
            "min_time_index": tmin,
            "max_time_index": tmax,
            "clicks": nc,
            "purchases": np_,
            "purchase_without_click_anomaly": na,
            "ctr": nc / nr if nr else 0.0,
            "cvr_given_click": np_ / nc if nc else 0.0,
            "ctcvr": np_ / nr if nr else 0.0,
        }
    anomaly_rate = total_anomaly / n_rank if n_rank else 0.0
    print(f"  G2 purchase_without_click anomalies: {total_anomaly:,} ({anomaly_rate:.6%})")
    for sp, info in split_summary.items():
        print(
            f"    split={sp}: rows={info['rows']:,}, sess={info['sessions']:,}, "
            f"time=[{info['min_time_index']}, {info['max_time_index']}], "
            f"CTR={info['ctr']:.4f}, CVR={info['cvr_given_click']:.4f}, CTCVR={info['ctcvr']:.5f}"
        )

    print("[3/6] Checking target_item_price distribution & performing leak-free price backfill...")
    price_q = con.execute("""
        SELECT
            COUNT(*) AS n_total,
            SUM(CASE WHEN target_item_price IS NULL OR target_item_price <= 0 THEN 1 ELSE 0 END) AS n_invalid,
            MIN(target_item_price) FILTER (WHERE target_item_price > 0) AS p_min,
            QUANTILE_CONT(target_item_price, 0.05) FILTER (WHERE target_item_price > 0) AS p05,
            QUANTILE_CONT(target_item_price, 0.25) FILTER (WHERE target_item_price > 0) AS p25,
            QUANTILE_CONT(target_item_price, 0.50) FILTER (WHERE target_item_price > 0) AS p50,
            QUANTILE_CONT(target_item_price, 0.75) FILTER (WHERE target_item_price > 0) AS p75,
            QUANTILE_CONT(target_item_price, 0.95) FILTER (WHERE target_item_price > 0) AS p95,
            MAX(target_item_price) FILTER (WHERE target_item_price > 0) AS p_max
        FROM rank_raw
    """).fetchone()
    price_stats = {
        "n_total": price_q[0],
        "n_invalid_or_nonpos": price_q[1],
        "raw_quantiles": {
            "min": price_q[2], "p05": price_q[3], "p25": price_q[4],
            "p50": price_q[5], "p75": price_q[6], "p95": price_q[7], "max": price_q[8],
        },
        "yuan_quantiles_div100": {
            k: (v / divisor if v is not None else None)
            for k, v in zip(["min", "p05", "p25", "p50", "p75", "p95", "max"], price_q[2:9])
        },
    }
    print(
        f"  Price raw p25/p50/p75/p95: {price_q[4]:.1f} / {price_q[5]:.1f} / {price_q[6]:.1f} / {price_q[7]:.1f} "
        f"-> Yuan: {price_q[4]/divisor:.2f} / {price_q[5]/divisor:.2f} / {price_q[6]/divisor:.2f} / {price_q[7]/divisor:.2f}"
    )

    con.execute("""
        CREATE TABLE rank_valid AS
        SELECT r.*
        FROM rank_raw r
        INNER JOIN item_ids i ON r.target_item_id = i.item_id
        WHERE NOT (r.is_purchased = 1 AND r.is_clicked = 0);
    """)
    n_rank_valid = con.execute("SELECT COUNT(*) FROM rank_valid").fetchone()[0]
    print(f"  Cleaned rank rows: {n_rank_valid:,} (dropped {n_rank - n_rank_valid:,}, {(n_rank-n_rank_valid)/n_rank:.4%})")

    con.execute(f"""
        CREATE TABLE train_item_agg AS
        SELECT
            target_item_id AS item_id,
            COUNT(*) AS train_imp_cnt,
            SUM(is_clicked) AS train_click_cnt,
            SUM(is_purchased) AS train_purchase_cnt,
            MEDIAN(target_item_price) FILTER (WHERE target_item_price >= {min_raw_price}) / {divisor} AS price_median_yuan,
            ARG_MAX(target_item_price, time_index) FILTER (WHERE target_item_price >= {min_raw_price}) / {divisor} AS price_latest_yuan
        FROM rank_valid
        WHERE split = 'train'
        GROUP BY target_item_id;
    """)

    con.execute(f"""
        CREATE TABLE items_enriched AS
        SELECT
            i.*,
            COALESCE(a.train_imp_cnt, 0) AS train_imp_cnt,
            COALESCE(a.train_click_cnt, 0) AS train_click_cnt,
            COALESCE(a.train_purchase_cnt, 0) AS train_purchase_cnt,
            a.price_median_yuan,
            a.price_latest_yuan,
            CASE WHEN a.price_median_yuan IS NULL THEN 1 ELSE 0 END AS price_missing,
            CASE WHEN COALESCE(a.train_imp_cnt, 0) <= {tail_max} THEN 'tail' ELSE 'head' END AS item_popularity
        FROM items_raw i
        LEFT JOIN train_item_agg a ON i.item_id = a.item_id;
    """)
    item_price_cov = con.execute("""
        SELECT
            COUNT(*),
            SUM(CASE WHEN price_missing = 0 THEN 1 ELSE 0 END),
            SUM(CASE WHEN item_popularity = 'tail' THEN 1 ELSE 0 END)
        FROM items_enriched
    """).fetchone()
    print(
        f"  items_enriched: {item_price_cov[0]:,} items, "
        f"price backfilled={item_price_cov[1]:,} ({item_price_cov[1]/item_price_cov[0]:.2%}), "
        f"tail items={item_price_cov[2]:,} ({item_price_cov[2]/item_price_cov[0]:.2%})"
    )
    con.execute(f"COPY items_enriched TO '{proc_dir}/items_enriched.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    print("[4/6] Tagging 4 diagnostic slices & writing rank_clean.parquet / recall_clean.parquet...")
    con.execute(f"""
        CREATE TABLE rank_clean AS
        SELECT
            r.*,
            r.target_item_price / {divisor} AS target_item_price_yuan,
            CASE
                WHEN LENGTH(COALESCE(r.query, '')) >= {complex_min_len}
                     OR REGEXP_MATCHES(COALESCE(r.query, ''), '{COMPLEX_QUERY_REGEX}')
                THEN 'complex_multi_constraint'
                ELSE 'simple_short'
            END AS query_complexity,
            CASE
                WHEN (COALESCE(LEN(r.recently_clicked_item_ids), 0) + COALESCE(LEN(r.recently_purchased_item_ids), 0)) <= {cold_max}
                THEN 'cold_start'
                ELSE 'active'
            END AS user_activity,
            COALESCE(ie.item_popularity, 'tail') AS item_popularity,
            CASE WHEN ie.price_missing = 0 THEN 'has_price' ELSE 'price_unknown' END AS price_completeness
        FROM rank_valid r
        LEFT JOIN items_enriched ie ON r.target_item_id = ie.item_id;
    """)
    con.execute(f"COPY rank_clean TO '{proc_dir}/rank_clean.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    con.execute(f"""
        CREATE TABLE recall_clean AS
        SELECT
            *,
            CASE
                WHEN LENGTH(COALESCE(query, '')) >= {complex_min_len}
                     OR REGEXP_MATCHES(COALESCE(query, ''), '{COMPLEX_QUERY_REGEX}')
                THEN 'complex_multi_constraint'
                ELSE 'simple_short'
            END AS query_complexity
        FROM recall_raw;
    """)
    con.execute(f"COPY recall_clean TO '{proc_dir}/recall_clean.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    slice_dist = {}
    for col in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]:
        rows = con.execute(f"""
            SELECT {col}, COUNT(*) AS cnt
            FROM rank_clean
            WHERE split = 'test'
            GROUP BY {col}
        """).fetchall()
        tot = sum(r[1] for r in rows)
        slice_dist[f"rank_test_{col}"] = {r[0]: {"count": r[1], "ratio": r[1] / tot if tot else 0.0} for r in rows}

    rc_rows = con.execute("""
        SELECT split, query_complexity, COUNT(*) FROM recall_clean GROUP BY split, query_complexity ORDER BY split, query_complexity
    """).fetchall()
    slice_dist["recall_query_complexity"] = [
        {"split": r[0], "query_complexity": r[1], "count": r[2]} for r in rc_rows
    ]

    print(f"[5/6] Creating Stratified Agent Subset (train={sub_train_n:,} exposures, test={sub_test_sess_n:,} sessions)...")
    con.execute(f"""
        CREATE TABLE agent_subset_train AS
        WITH strata AS (
            SELECT
                *,
                query_complexity || '|' || user_activity || '|' || item_popularity AS stratum,
                HASH(user_id, session_id, target_item_id, {seed}) AS h
            FROM rank_clean
            WHERE split = 'train'
        ),
        counts AS (
            SELECT stratum, COUNT(*) AS s_cnt,
                   GREATEST(1, CAST(ROUND(COUNT(*) * 1.0 * {sub_train_n} / (SELECT COUNT(*) FROM strata)) AS BIGINT)) AS quota
            FROM strata
            GROUP BY stratum
        ),
        ranked AS (
            SELECT s.*, c.quota, ROW_NUMBER() OVER (PARTITION BY s.stratum ORDER BY s.h) AS rn
            FROM strata s
            JOIN counts c ON s.stratum = c.stratum
        )
        SELECT * EXCLUDE (stratum, h, quota, rn)
        FROM ranked
        WHERE rn <= quota
        LIMIT {sub_train_n};
    """)
    n_sub_train = con.execute("SELECT COUNT(*) FROM agent_subset_train").fetchone()[0]
    con.execute(f"COPY agent_subset_train TO '{proc_dir}/agent_subset_train.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    con.execute("""
        CREATE TABLE test_common_sessions AS
        SELECT rc.*
        FROM recall_clean rc
        WHERE rc.split = 'test'
          AND EXISTS (
              SELECT 1 FROM rank_clean rk
              WHERE rk.split = 'test' AND rk.session_id = rc.session_id AND rk.user_id = rc.user_id
          );
    """)
    n_common_test = con.execute("SELECT COUNT(*) FROM test_common_sessions").fetchone()[0]

    con.execute(f"""
        CREATE TABLE agent_subset_test_sessions AS
        WITH strata AS (
            SELECT
                *,
                HASH(user_id, session_id, {seed}) AS h
            FROM test_common_sessions
        ),
        counts AS (
            SELECT query_complexity, COUNT(*) AS s_cnt,
                   GREATEST(1, CAST(ROUND(COUNT(*) * 1.0 * {sub_test_sess_n} / (SELECT COUNT(*) FROM strata)) AS BIGINT)) AS quota
            FROM strata
            GROUP BY query_complexity
        ),
        ranked AS (
            SELECT s.*, c.quota, ROW_NUMBER() OVER (PARTITION BY s.query_complexity ORDER BY s.h) AS rn
            FROM strata s
            JOIN counts c ON s.query_complexity = c.query_complexity
        )
        SELECT * EXCLUDE (h, quota, rn)
        FROM ranked
        WHERE rn <= quota
        LIMIT {sub_test_sess_n};
    """)
    n_sub_test_sess = con.execute("SELECT COUNT(*) FROM agent_subset_test_sessions").fetchone()[0]
    con.execute(f"COPY agent_subset_test_sessions TO '{proc_dir}/agent_subset_test_sessions.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    con.execute("""
        CREATE TABLE agent_subset_test_rank AS
        SELECT rk.*
        FROM rank_clean rk
        INNER JOIN agent_subset_test_sessions ts
          ON rk.session_id = ts.session_id AND rk.user_id = ts.user_id
        WHERE rk.split = 'test';
    """)
    n_sub_test_rank = con.execute("SELECT COUNT(*) FROM agent_subset_test_rank").fetchone()[0]
    con.execute(f"COPY agent_subset_test_rank TO '{proc_dir}/agent_subset_test_rank.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);")

    print(
        f"  Agent subset saved: train_exposures={n_sub_train:,}, "
        f"test_sessions={n_sub_test_sess:,} (from {n_common_test:,} common test sessions), "
        f"test_rank_exposures={n_sub_test_rank:,}"
    )

    print("[6/6] Writing reports/phase0_gate_report.json & .md...")
    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "tables": {
            "items_lite_rows": n_items[0],
            "items_lite_unique_ids": n_items[1],
            "recall_lite_sessions": n_recall,
            "rank_lite_raw_rows": n_rank,
            "rank_clean_rows": n_rank_valid,
        },
        "gate_g1": {
            "matched_rows": g1_stats[1],
            "total_rows": g1_stats[0],
            "coverage": g1_coverage,
            "threshold": cfg["gates"]["g1_min_join_coverage"],
            "pass": g1_pass,
        },
        "gate_g2": {
            "purchase_without_click_anomalies": total_anomaly,
            "anomaly_rate": anomaly_rate,
            "splits": split_summary,
        },
        "price_backfill": {
            "price_stats": price_stats,
            "items_with_backfilled_price": item_price_cov[1],
            "items_price_coverage": item_price_cov[1] / item_price_cov[0],
            "tail_items_count": item_price_cov[2],
            "tail_items_ratio": item_price_cov[2] / item_price_cov[0],
        },
        "slice_distributions": slice_dist,
        "agent_subset": {
            "seed": seed,
            "train_exposures": n_sub_train,
            "common_test_sessions_available": n_common_test,
            "test_sessions": n_sub_test_sess,
            "test_rank_exposures": n_sub_test_rank,
        },
    }

    json_path = rep_dir / "phase0_gate_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_lines = [
        "# Phase 0 门禁核验报告（G1–G2 + 预处理）",
        "",
        f"- 运行耗时：`{report['elapsed_sec']}s`",
        f"- **门禁 G1（跨表 Join 覆盖率）**：`{g1_coverage:.6f}` (`{g1_stats[1]:,}/{g1_stats[0]:,}`) -> **{'PASS' if g1_pass else 'FAIL'}**",
        f"- **门禁 G2（双标签一致性）**：未点击直接购买异常行 `{total_anomaly:,}` (`{anomaly_rate:.6%}`)，已按 ESMM 口径清洗。",
        "",
        "## 各 Split 曝光与转化统计",
        "| Split | 曝光行数 | 会话数 | 用户数 | time_index 范围 | CTR | CVR (click->buy) | CTCVR |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for sp, info in split_summary.items():
        md_lines.append(
            f"| {sp} | {info['rows']:,} | {info['sessions']:,} | {info['users']:,} | "
            f"[{info['min_time_index']}, {info['max_time_index']}] | "
            f"{info['ctr']:.4f} | {info['cvr_given_click']:.4f} | {info['ctcvr']:.5f} |"
        )
    md_lines += [
        "",
        "## 价格分位与防泄漏回填（仅用 train 聚合）",
        f"- 原始 `target_item_price` 分位（min/p25/p50/p75/p95/max）："
        f"`{price_q[2]:.1f} / {price_q[4]:.1f} / {price_q[5]:.1f} / {price_q[6]:.1f} / {price_q[7]:.1f} / {price_q[8]:.1f}`",
        f"- 换算为元（`/ {divisor:.0f}`）："
        f"`{price_q[2]/divisor:.2f} / {price_q[4]/divisor:.2f} / {price_q[5]/divisor:.2f} / {price_q[6]/divisor:.2f} / {price_q[7]/divisor:.2f} / {price_q[8]/divisor:.2f}`",
        f"- 6.63M 商品库价格回填覆盖率：`{item_price_cov[1]:,}/{item_price_cov[0]:,}` (`{item_price_cov[1]/item_price_cov[0]:.2%}`)，其余标记 `price_missing=1`（三态 `UNKNOWN`）。",
        "",
        "## 四组诊断切片分布（`rank_clean` Test 集）",
    ]
    for k, v in slice_dist.items():
        if k.startswith("rank_test_"):
            parts = ", ".join(f"`{sk}`: {sv['count']:,} ({sv['ratio']:.2%})" for sk, sv in v.items())
            md_lines.append(f"- **{k}**：{parts}")
    md_lines += [
        "",
        "## Stratified Agent Subset（`seed=42`）",
        f"- 训练曝光：`{n_sub_train:,}` 条",
        f"- 测试会话：`{n_sub_test_sess:,}` 条（对应测试曝光 `{n_sub_test_rank:,}` 条）",
    ]
    with open(rep_dir / "phase0_gate_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Done in {time.time()-t0:.1f}s. Report saved to {json_path}")


if __name__ == "__main__":
    main()
