#!/usr/bin/env python3
"""Phase 2 Step 6: Aggregate Experiment 1 (B1-B6 + Ours + Stress-500) and B7 (Tier 2) into phase2_summary.md & .json."""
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
    parser.add_argument("--config", default="p3/configs/phase2.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rep_dir = Path(cfg["paths"]["reports_dir"])
    files = {
        "b1": load_json(rep_dir / "b1_bm25.json"),
        "b2": load_json(rep_dir / "b2_bge_ft.json"),
        "b3": load_json(rep_dir / "b3_lcrec.json"),
        "b4": load_json(rep_dir / "b4_hybrid.json"),
        "b5": load_json(rep_dir / "b5_rewrite.json"),
        "b6a": load_json(rep_dir / "b6a_workflow.json"),
        "b6b": load_json(rep_dir / "b6b_naive_react.json"),
        "ours": load_json(rep_dir / "ours_agentic_search.json"),
        "stress": load_json(rep_dir / "phase2_stress_test.json"),
        "b7": load_json(rep_dir / "b7_tier2_llm_rank.json"),
        "b8": load_json(rep_dir / "b8_din.json"),
        "b9": load_json(rep_dir / "b9_dcnv2.json"),
        "b10_ple": load_json(rep_dir / "b10_ple.json"),
    }

    lines = [
        "# Phase 2 实验汇总报告：前端 Agentic Search 闭环（实验 1 & B7 Tier 2）",
        "",
        "## 一、实验 1（控制组 1）：原生 4K Agent 子集召回横向对比（H1 验证）",
        "",
        "| 方法 | R@10 | R@50 | HR@50 | 复杂切片 R@50 | 简单切片 R@50 | CSR_nv@10 | 空候选率 | 平均轮数 | 延迟(ms/q) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    ret_rows = [
        ("B1 BM25", files["b1"], "agent_subset_test", None, "1.0"),
        ("B2 BGE-ft", files["b2"], "agent_subset_test", None, "1.0"),
        ("B3 LC-Rec (GR)", files["b3"], "agent_subset_test", None, "1.0"),
        ("B4 Hybrid + Rule (Tier1)", files["b4"], "agent_subset_test", None, "1.0"),
        ("B5 Single-Turn Rewrite", files["b5"], "agent_subset_test", None, "1.0"),
        ("B6a Fixed Workflow", files["b6a"], "agent_subset_test", "agent_subset_test", None),
        ("B6b Naive ReAct", files["b6b"], "agent_subset_test", "agent_subset_test", None),
        ("**Ours Agentic Search**", files["ours"], "agent_subset_test", "agent_subset_test", None),
    ]

    for name, d, k_sub, k_csr, fixed_turn in ret_rows:
        if not d:
            lines.append(f"| {name} | - | - | - | - | - | - | - | - | - |")
            continue
        sm = d.get(k_sub, {})
        bc = d.get("by_query_complexity", {})
        c_r50 = bc.get("complex_multi_constraint", {}).get("Recall@50")
        s_r50 = bc.get("simple_short", {}).get("Recall@50")
        csr = sm.get("CSR_non_violation@10") if k_csr else None
        emp = sm.get("empty_candidate_rate")
        turns = d.get("avg_tool_turns", fixed_turn)
        ms = d.get("avg_ms_per_query") or sm.get("avg_ms_per_query") or sm.get("avg_llm_ms_per_query")
        lines.append(
            f"| {name} | {fmt(sm.get('Recall@10'))} | {fmt(sm.get('Recall@50'))} | {fmt(sm.get('HR@50'))} | "
            f"{fmt(c_r50)} | {fmt(s_r50)} | {fmt(csr)} | {fmt(emp)} | {fmt(turns, 2)} | {fmt(ms, 1)} |"
        )

    lines.extend(["", "## 二、独立 500 条复杂多约束压力测试集（独立分表，不与原生集混算）", ""])
    st = files["stress"]
    if st:
        lines.extend(
            [
                "| 方法 | R@10 | R@50 | HR@50 | CSR_strict@10 | CSR_nv@10 | 空候选率 | 有价锚点 R@50 | 价格未知锚点 R@50 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, key in [
            ("B4 Hybrid + Rule", "B4_Hybrid_RuleFilter"),
            ("B6a Strict (无三态/无松弛)", "B6a_Strict_NoUnknown_NoRelax"),
            ("**Ours (三态 + 3级松弛)**", "Ours_Agentic_ThreeState_Relax"),
        ]:
            m = st.get(key, {})
            lines.append(
                f"| {label} | {fmt(m.get('Recall@10'))} | {fmt(m.get('Recall@50'))} | {fmt(m.get('HR@50'))} | "
                f"{fmt(m.get('CSR_strict@10'))} | {fmt(m.get('CSR_non_violation@10'))} | {fmt(m.get('empty_candidate_rate'))} | "
                f"{fmt(m.get('anchor_has_price', {}).get('Recall@50'))} | {fmt(m.get('anchor_price_unknown', {}).get('Recall@50'))} |"
            )
    else:
        lines.append("_压力测试集尚未运行。_")

    lines.extend(
        [
            "",
            "## 三、实验 2 前半（H2 初始对照）：B7 (Tier 2 纯 LLM Listwise) vs 传统精排（4K Agent 子集）",
            "",
            "| 排序模型 | CTR-AUC | CTR-GAUC | NDCG@10 | CTR-ECE | CVR-AUC | 排序耗时(ms/sess) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    b7 = files["b7"]
    if b7:
        c7 = b7.get("agent_subset_test_ctr", {})
        v7 = b7.get("agent_subset_test_cvr", {})
        lines.append(
            f"| **B7 Tier 2 (Qwen2.5-7B Listwise)** | {fmt(c7.get('AUC'))} | {fmt(c7.get('GAUC'))} | "
            f"{fmt(c7.get('NDCG@10'))} | {fmt(c7.get('ECE'), 5)} | {fmt(v7.get('AUC'))} | {fmt(b7.get('avg_ms_per_session'), 1)} |"
        )
    for name, key in [("B8 DIN (FuxiCTR)", "b8"), ("B9 DCN-V2 (FuxiCTR)", "b9"), ("B10 PLE (torch-rechub)", "b10_ple")]:
        d = files[key]
        if not d:
            continue
        cm = d.get("agent_subset_test_ctr", {})
        vm = d.get("agent_subset_test_cvr", {})
        lines.append(
            f"| {name} | {fmt(cm.get('AUC'))} | {fmt(cm.get('GAUC'))} | - | {fmt(cm.get('ECE'), 5)} | {fmt(vm.get('AUC'))} | <5.0 |"
        )

    md_path = rep_dir / "phase2_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(rep_dir / "phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(files, f, ensure_ascii=False, indent=2)
    print(f"[Phase 2 Summary] Wrote {md_path} and phase2_summary.json", flush=True)


if __name__ == "__main__":
    main()
