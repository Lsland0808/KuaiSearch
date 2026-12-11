#!/usr/bin/env python3
"""Phase 1 Step 8: Aggregate B1-B5 retrieval and B8-B10 ranking baseline reports into phase1_summary.json/.md."""
import argparse
import json
from pathlib import Path
import yaml


def load_json(p: Path):
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def fmt(v, digits=4):
    if v is None:
        return "-"
    return f"{v:.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="p3/configs/phase1.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rep_dir = Path(cfg["paths"]["reports_dir"])

    b1 = load_json(rep_dir / "b1_bm25.json")
    b2 = load_json(rep_dir / "b2_bge_ft.json")
    b3 = load_json(rep_dir / "b3_lcrec.json")
    b4 = load_json(rep_dir / "b4_hybrid.json")
    b5 = load_json(rep_dir / "b5_rewrite.json")
    b8 = load_json(rep_dir / "b8_din.json")
    b9 = load_json(rep_dir / "b9_dcnv2.json")
    b10_esmm = load_json(rep_dir / "b10_esmm.json")
    b10_ple = load_json(rep_dir / "b10_ple.json")

    summary = {
        "retrieval": {"B1_BM25": b1, "B2_BGE_ft": b2, "B3_LCRec": b3, "B4_Hybrid": b4, "B5_Rewrite": b5},
        "ranking": {"B8_DIN": b8, "B9_DCNv2": b9, "B10_ESMM": b10_esmm, "B10_PLE": b10_ple},
    }
    with open(rep_dir / "phase1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "# Project 3 Phase 1 基线复现总表（B1–B5 召回 + B8–B10 精排）",
        "",
        "## 一、召回层基线（B1–B5）与原论文锚点对照",
        "### 1.1 官方全量 Test 集（8,468 sessions）",
        "| 编号 | 方法 | R@10 | R@50 | R@100 | HR@10 | HR@50 | HR@100 | 论文锚点 (R@50 / HR@50) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for code, name, obj, anchor in [
        ("B1", "BM25 (`bm25s`)", b1, "0.156 / 0.209"),
        ("B2", "BGE-base (fine-tuned)", b2, "0.229 / 0.303"),
        ("B4", "BM25 + BGE-ft Hybrid (Tier 1)", b4, "- (强传统基线)"),
    ]:
        m = obj.get("full_test", {}) if obj else {}
        lines.append(
            f"| **{code}** | {name} | {fmt(m.get('Recall@10'))} | {fmt(m.get('Recall@50'))} | {fmt(m.get('Recall@100'))} | "
            f"{fmt(m.get('HR@10'))} | {fmt(m.get('HR@50'))} | {fmt(m.get('HR@100'))} | {anchor} |"
        )

    lines += [
        "",
        "### 1.2 Stratified Agent Subset（4,000 test sessions，严格同集对照）",
        "| 编号 | 方法 | R@10 | R@50 | HR@10 | HR@50 | 复杂切片 R@50 | 简单切片 R@50 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for code, name, obj in [
        ("B1", "BM25", b1),
        ("B2", "BGE-base (ft)", b2),
        ("B3", "LC-Rec (GR, mT5-base)", b3),
        ("B4", "Hybrid (BM25+BGE-ft, Tier 1)", b4),
        ("B5", "Single-turn LLM Rewrite + Hybrid", b5),
    ]:
        m = obj.get("agent_subset_test", {}) if obj else {}
        sl = obj.get("by_query_complexity", {}) if obj else {}
        c_r50 = sl.get("complex_multi_constraint", {}).get("Recall@50")
        s_r50 = sl.get("simple_short", {}).get("Recall@50")
        lines.append(
            f"| **{code}** | {name} | {fmt(m.get('Recall@10'))} | {fmt(m.get('Recall@50'))} | "
            f"{fmt(m.get('HR@10'))} | {fmt(m.get('HR@50'))} | {fmt(c_r50)} | {fmt(s_r50)} |"
        )

    lines += [
        "",
        "---",
        "## 二、精排层基线（B8–B10，官方全量 Test 494K 曝光）",
        "| 编号 | 模型 | CTR-AUC | CTR-GAUC | CVR-AUC | CTCVR-AUC | LogLoss | ECE | 论文锚点 (ROC-AUC) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for code, name, obj, anchor in [
        ("B8", "DIN (`FuxiCTR`)", b8, "0.6262"),
        ("B9", "DCN-V2 (`FuxiCTR`)", b9, "0.6239"),
        ("B10", "ESMM (`torch-rechub`)", b10_esmm, "- (多任务)"),
        ("B10", "PLE (`torch-rechub`)", b10_ple, "- (多任务)"),
    ]:
        ctr = obj.get("full_test_ctr", {}) if obj else {}
        cvr = obj.get("full_test_cvr", {}) if obj else {}
        ctcvr = obj.get("full_test_ctcvr", {}) if obj else {}
        lines.append(
            f"| **{code}** | {name} | {fmt(ctr.get('AUC'))} | {fmt(ctr.get('GAUC'))} | "
            f"{fmt(cvr.get('AUC'))} | {fmt(ctcvr.get('AUC'))} | {fmt(ctr.get('LogLoss'))} | {fmt(ctr.get('ECE'), 5)} | {anchor} |"
        )

    md_path = rep_dir / "phase1_summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Step 8] Phase 1 summary written to {md_path}")


if __name__ == "__main__":
    main()
