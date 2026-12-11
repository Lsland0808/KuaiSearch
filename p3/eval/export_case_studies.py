#!/usr/bin/env python3
"""Phase 4 Step 2: Automatically export qualitative Case Studies (Success + UNKNOWN + Relaxation + Failure) into Markdown."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase4.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["paths"]["processed_dir"])
    agent_dir = Path(cfg["paths"]["agent_out_dir"])
    pred_dir = Path(cfg["paths"]["collab_pred_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)
    n_k = int(cfg["case_studies"]["n_per_category"])

    te_df = pq.read_table(
        proc_dir / "agent_subset_test_rank.parquet",
        columns=["session_id", "query", "target_item_id", "target_item_price_yuan", "is_clicked", "is_purchased", "query_complexity", "price_completeness"],
    ).to_pandas()
    ev_path = agent_dir / "agent_item_evidence_test.parquet"
    ev_df = pq.read_table(ev_path).to_pandas() if ev_path.exists() else None
    it_df = pq.read_table(proc_dir / "items_enriched.parquet", columns=["item_id", "item_title", "brand_name", "category_level3_name"]).to_pandas()
    id_to_meta = {
        int(iid): (t or "", b or "UNKNOWN", c or "")
        for iid, t, b, c in zip(it_df["item_id"], it_df["item_title"], it_df["brand_name"], it_df["category_level3_name"])
    }

    p3 = np.load(pred_dir / "ple_tier3_ctr.npy") if (pred_dir / "ple_tier3_ctr.npy").exists() else np.load(pred_dir / "dcnv2_tier3_ctr.npy")
    p4 = np.load(pred_dir / "ple_tier4_full_ctr.npy") if (pred_dir / "ple_tier4_full_ctr.npy").exists() else np.load(pred_dir / "dcnv2_tier4_full_ctr.npy")

    te_df["p_tier3"] = p3
    te_df["p_tier4"] = p4
    te_df["gain_t4_minus_t3"] = p4 - p3
    if ev_df is not None and len(ev_df) == len(te_df):
        for col in ["hard_price_state", "hard_brand_state", "hard_category_state", "relax_level", "tool_turns", "budget_delta"]:
            te_df[col] = ev_df[col].to_numpy()
    else:
        for col in ["hard_price_state", "hard_brand_state", "hard_category_state", "relax_level", "tool_turns", "budget_delta"]:
            te_df[col] = 0

    lines = ["# Phase 4 定性 Case Study 报告（自动筛选代表性样本）", ""]

    def append_section(title: str, sub: pd.DataFrame):
        lines.extend([f"## {title}", ""])
        if len(sub) == 0:
            lines.extend(["_无满足筛选条件的样本。_", ""])
            return
        lines.extend(
            [
                "| Session | Query | 目标商品 | 价格(元) | 三态(P/B/C) | 松弛/轮数 | Tier 3 分 | Tier 4 分 | 点击/购买 |",
                "|---|---|---|---:|:---:|:---:|---:|---:|:---:|",
            ]
        )
        for _, r in sub.head(n_k).iterrows():
            t, b, c = id_to_meta.get(int(r["target_item_id"]), ("", "", ""))
            pr = f"{r['target_item_price_yuan']:.1f}" if pd.notna(r["target_item_price_yuan"]) else "UNKNOWN"
            tri = f"{int(r['hard_price_state'])}/{int(r['hard_brand_state'])}/{int(r['hard_category_state'])}"
            rl = f"L{int(r['relax_level'])} / {int(r['tool_turns'])}T"
            lbl = f"{int(r['is_clicked'])}/{int(r['is_purchased'])}"
            lines.append(
                f"| `{int(r['session_id'])}` | {str(r['query'])[:24]} | {t[:26]} ({b}) | {pr} | `{tri}` | `{rl}` | "
                f"{r['p_tier3']:.4f} | **{r['p_tier4']:.4f}** | {lbl} |"
            )
        lines.append("")

    # 1. Complex query positive items boosted by Tier 4 over Tier 3
    s1 = te_df[(te_df["is_clicked"] == 1) & (te_df["query_complexity"] == "complex_multi_constraint")].sort_values(
        "gain_t4_minus_t3", ascending=False
    )
    append_section("一、复杂查询正样本：Tier 4 显著拉升点击/转化商品", s1)

    # 2. Price UNKNOWN positive items preserved and ranked well
    s2 = te_df[(te_df["is_clicked"] == 1) & (te_df["price_completeness"] == "price_unknown")].sort_values(
        "gain_t4_minus_t3", ascending=False
    )
    append_section("二、价格缺失（UNKNOWN）商品：三态编码避免误杀案例", s2)

    # 3. Relaxation triggered cases
    s3 = te_df[(te_df["is_clicked"] == 1) & (te_df["relax_level"] > 0)].sort_values("gain_t4_minus_t3", ascending=False)
    append_section("三、松弛回退触发案例（Level 1–3 避免空候选）", s3)

    # 4. Honest failure / degradation cases where Tier 4 dropped a clicked item
    s4 = te_df[(te_df["is_clicked"] == 1)].sort_values("gain_t4_minus_t3", ascending=True)
    append_section("四、边界与失败案例复盘（Tier 4 相对 Tier 3 打分下降的真实点击样本）", s4)

    out_path = rep_dir / "phase4_case_studies.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Phase4 Case Studies] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
