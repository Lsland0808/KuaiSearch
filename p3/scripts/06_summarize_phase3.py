#!/usr/bin/env python3
"""Phase 3 Step 4: Generate phase3_summary.md & .json covering Exp 2 (Tier 2 vs 3), Exp 3 (Tier 3 vs 4 + Ablations + Bootstrap), Exp 4 (4 Slices)."""
import argparse
import json
from pathlib import Path
import yaml


def load_json(p: Path):
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase3.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rep_dir = Path(cfg["paths"]["reports_dir"])

    fuxi = load_json(rep_dir / "phase3_fuxictr_collab.json") or {}
    ple = load_json(rep_dir / "phase3_ple_collab.json") or {}
    bs = load_json(rep_dir / "phase3_bootstrap_slices.json") or {}

    lines = [
        "# Phase 3 实验汇总报告：同候选协同精排、特征消融与切片诊断（实验 2 / 3 / 4）",
        "",
        "## 一、实验 2（控制组 2A，验证 H2）：Tier 3 轻量精排 vs Tier 2 纯 LLM Listwise",
        "",
        "| 对比组 | Tier 3 GAUC | Tier 2 GAUC | $\\Delta$GAUC (95% CI) | $p$-value | Tier 3 ECE | Tier 2 ECE |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for name, d in bs.get("exp2_tier3_vs_tier2", {}).items():
        g = d.get("GAUC", {})
        ci = f"[{fmt(g.get('ci95_low'))}, {fmt(g.get('ci95_high'))}]"
        lines.append(
            f"| {name} | {fmt(g.get('metric_A'))} | {fmt(g.get('metric_B'))} | "
            f"{fmt(g.get('delta'))} {ci} | {fmt(g.get('p_value_one_sided'))} | "
            f"{fmt(d.get('ECE_A'), 5)} | {fmt(d.get('ECE_B'), 5)} |"
        )

    lines.extend(
        [
            "",
            "## 二、实验 3（控制组 2B，验证 H3 核心创新）：Tier 4（+Agent 特征）vs Tier 3（常规特征）",
            "",
            "| 架构 / 任务 | Tier 3 GAUC | Tier 4 GAUC | $\\Delta$GAUC (95% CI) | $p$-value (单侧) | 显著 ($p<0.05$) | $\\Delta$NDCG@10 |",
            "|---|---:|---:|---|---:|:---:|---:|",
        ]
    )
    for name, d in bs.get("exp3_tier4_vs_tier3", {}).items():
        g = d.get("GAUC", {})
        nd = d.get("NDCG@10", {})
        ci = f"[{fmt(g.get('ci95_low'))}, {fmt(g.get('ci95_high'))}]"
        sig = "YES" if g.get("significant_p05") else "NO"
        lines.append(
            f"| **{name}** | {fmt(g.get('metric_B'))} | {fmt(g.get('metric_A'))} | "
            f"{fmt(g.get('delta'))} {ci} | {fmt(g.get('p_value_one_sided'))} | {sig} | {fmt(nd.get('delta'))} |"
        )

    lines.extend(
        [
            "",
            "### 2.1 三组 Agent 特征消融（正 $\\Delta$ 表示移除该特征组后性能下降，即该组正向贡献）",
            "",
            "| 消融对比（Full vs w/o Group） | Full GAUC | Ablated GAUC | $\\Delta$GAUC (95% CI) | $p$-value |",
            "|---|---:|---:|---|---:|",
        ]
    )
    for name, d in bs.get("exp3_ablations", {}).items():
        g = d.get("GAUC", {})
        ci = f"[{fmt(g.get('ci95_low'))}, {fmt(g.get('ci95_high'))}]"
        lines.append(
            f"| {name} | {fmt(g.get('metric_A'))} | {fmt(g.get('metric_B'))} | "
            f"{fmt(g.get('delta'))} {ci} | {fmt(g.get('p_value_one_sided'))} |"
        )

    lines.extend(["", "## 三、实验 4：四大切片诊断（PLE Tier 3 vs Tier 4 CTR-GAUC / AUC）", ""])
    s_t3 = bs.get("exp4_slices", {}).get("Tier3_PLE_CTR", {})
    s_t4 = bs.get("exp4_slices", {}).get("Tier4_PLE_CTR", {})
    lines.extend(
        [
            "| 切片维度 | 子切片 | 样本数 | Tier 3 AUC | Tier 4 AUC | Tier 3 GAUC | Tier 4 GAUC | $\\Delta$GAUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for dim in ["query_complexity", "user_activity", "item_popularity", "price_completeness"]:
        for val, m4 in s_t4.get(dim, {}).items():
            m3 = s_t3.get(dim, {}).get(val, {})
            g3, g4 = m3.get("GAUC"), m4.get("GAUC")
            dg = (g4 - g3) if (g3 is not None and g4 is not None) else None
            lines.append(
                f"| {dim} | {val} | {m4.get('n', '-')} | {fmt(m3.get('AUC'))} | {fmt(m4.get('AUC'))} | "
                f"{fmt(g3)} | {fmt(g4)} | {fmt(dg)} |"
            )

    md_path = rep_dir / "phase3_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(rep_dir / "phase3_summary.json", "w", encoding="utf-8") as f:
        json.dump({"fuxictr": fuxi, "ple": ple, "bootstrap_slices": bs}, f, ensure_ascii=False, indent=2)
    print(f"[Phase 3 Summary] Wrote {md_path} and phase3_summary.json", flush=True)


if __name__ == "__main__":
    main()
