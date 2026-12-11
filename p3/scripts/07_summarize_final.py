#!/usr/bin/env python3
"""Phase 4 Step 3: Aggregate Phase 0-4 results into final_project_report.md (H1-H4 verdict & Pareto summary)."""
import argparse
import json
from pathlib import Path
import yaml


def load_json(p: Path):
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase4.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rep_dir = Path(cfg["paths"]["reports_dir"])

    ours = load_json(rep_dir / "ours_agentic_search.json") or {}
    b4 = load_json(rep_dir / "b4_hybrid.json") or {}
    b6b = load_json(rep_dir / "b6b_naive_react.json") or {}
    p3_bs = load_json(rep_dir / "phase3_bootstrap_slices.json") or {}
    p4_rt = load_json(rep_dir / "phase4_router_pareto.json") or {}

    # Evaluate H1-H4 verdicts automatically from real JSON outputs
    h1_emp = ours.get("agent_subset_test", {}).get("empty_candidate_rate")
    h1_r50 = ours.get("by_query_complexity", {}).get("complex_multi_constraint", {}).get("Recall@50")
    b4_r50 = b4.get("by_query_complexity", {}).get("complex_multi_constraint", {}).get("Recall@50")
    h1_note = f"Complex R@50={fmt(h1_r50)} vs B4={fmt(b4_r50)}, empty_rate={fmt(h1_emp)}"

    h2_d = p3_bs.get("exp2_tier3_vs_tier2", {}).get("PLE_Tier3_vs_Tier2", {})
    h2_g = h2_d.get("GAUC", {})
    h2_note = f"PLE Tier3 GAUC={fmt(h2_g.get('metric_A'))} vs Tier2={fmt(h2_g.get('metric_B'))}, ECE={fmt(h2_d.get('ECE_A'), 5)} vs {fmt(h2_d.get('ECE_B'), 5)}"

    h3_d = p3_bs.get("exp3_tier4_vs_tier3", {}).get("PLE_CTR", {})
    h3_g = h3_d.get("GAUC", {})
    h3_note = f"PLE ΔGAUC={fmt(h3_g.get('delta'))}, 95% CI=[{fmt(h3_g.get('ci95_low'))}, {fmt(h3_g.get('ci95_high'))}], p={fmt(h3_g.get('p_value_one_sided'))}"

    bp = p4_rt.get("recommended_operating_point", {})
    h4_note = (
        f"tau={bp.get('threshold', '-')}, slow_ratio={fmt(bp.get('slow_path_ratio'), 2)}, "
        f"GAUC_drop={fmt(bp.get('gauc_drop_vs_all_slow_pct'), 2)}%, "
        f"latency_save={fmt(bp.get('latency_saving_pct'), 1)}%, token_save={fmt(bp.get('token_saving_pct'), 1)}%"
    )

    lines = [
        "# Project 3 最终实验总报告（KuaiSearch-Lite Agentic Search × 轻量精排协同系统）",
        "",
        "## 一、四大核心科学假设（H1–H4）最终核验总表",
        "",
        "| 假设 | 核心命题 | 量化结果摘要 | 详情报告 |",
        "|---|---|---|---|",
        f"| **H1** | 前端多轮 Agent（三态核验 + 3级松弛）召回价值 | {h1_note} | `phase2_summary.md` |",
        f"| **H2** | 同候选下轻量判别式精排优于纯 LLM Listwise | {h2_note} | `phase3_summary.md` |",
        f"| **H3** | 注入 Intent Schema 特征带来统计显著协同净增益 | {h3_note} | `phase3_summary.md` |",
        f"| **H4** | 复杂度路由器在极低指标损失下大幅降低延迟与 Token | {h4_note} | `phase4_router_pareto.json` |",
        "",
        "## 二、实验 5：Complexity Router 帕累托前沿（`GAUC / NDCG@10` vs 延迟 & Token 成本）",
        "",
        "| 阈值 $\\tau$ | 慢路径占比 | CTR-AUC | CTR-GAUC | NDCG@10 | GAUC 损失(%) | 平均延迟(ms) | 延迟降幅(%) | 平均 Token | Token 降幅(%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in p4_rt.get("pareto_frontier", []):
        lines.append(
            f"| {r['threshold']:.1f} | {r['slow_path_ratio']*100:.1f}% | {r['CTR_AUC']:.4f} | "
            f"{r['CTR_GAUC']:.4f} | {r['NDCG@10']:.4f} | {r['gauc_drop_vs_all_slow_pct']:.2f}% | "
            f"{r['avg_latency_ms']:.1f} | {r['latency_saving_pct']:.1f}% | "
            f"{r['avg_tokens']:.1f} | {r['token_saving_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 三、全阶段分报告索引",
            "- Phase 0 门禁与价格回填：`p3/reports/phase0_gate_report.md`",
            "- Phase 1 召回（B1–B5）与全量精排（B8–B10）基线：`p3/reports/phase1_summary.md`",
            "- Phase 2 前端 Agentic Search（B6a/B6b/Ours/Stress-500）与 B7 Tier 2：`p3/reports/phase2_summary.md`",
            "- Phase 3 同候选协同精排、消融、Bootstrap 与四大切片：`p3/reports/phase3_summary.md`",
            "- Phase 4 定性 Case Study：`p3/reports/phase4_case_studies.md`",
        ]
    )

    out_path = rep_dir / "final_project_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Phase 4 Final Report] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
