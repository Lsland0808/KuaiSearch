#!/usr/bin/env python3
"""Aggregate all Phase 6 reports into phase6_summary.{json,md} with ready-to-paste report section."""
import argparse
import json
from pathlib import Path


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/phase6_distill")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    rep = out_dir / "reports"
    audit = _load(out_dir / "data/distill_data_audit.json")
    cache = _load(out_dir / "cache/cache_audit.json")
    router = _load(rep / "router_sweep.json")
    quant = _load(rep / "v100_quant_diagnostic.json")
    llm_lat = _load(rep / "stage5_llm_latency.json")
    comp_lat = _load(rep / "stage5_component_latency.json")
    recall = _load(rep / "stage5a_recall_csr.json")
    ranking = _load(rep / "stage5b_ranking_d6_d7.json")

    train_reports = {}
    for p in sorted(rep.glob("train_*.json")):
        d = _load(p)
        train_reports[d["tag"]] = d

    # Build stepwise e2e latency estimates strictly from measured components (no invented constants)
    b4_mean = comp_lat.get("b4_hybrid_bs1", {}).get("mean_ms", 0.0)
    rt_mean = comp_lat.get("router", {}).get("mean_ms", 0.0)
    ca_mean = comp_lat.get("cache_lookup", {}).get("mean_ms", 0.0)
    fl_mean = comp_lat.get("three_state_filter_relax", {}).get("mean_ms", 0.0)
    # Approximate single-request PLE time from measured batch timing (rows_per_s with ~30 items/req)
    ple_ms = 0.0
    if "D7-42" in comp_lat.get("ple_phase3_4_timing", {}):
        qps = comp_lat["ple_phase3_4_timing"]["D7-42"].get("request_qps", 0.0)
        if qps > 0:
            ple_ms = 1000.0 / qps

    tau08 = next((x for x in router.get("sweep", []) if abs(x["tau"] - 0.8) < 1e-6), None)
    e2e_table = []
    for tag, linfo in llm_lat.items():
        batch_llm = linfo["protocol_a_batch_ms_per_q"]
        bs1_llm = linfo["protocol_b_total"]["mean_ms"]
        bs1_ttft = linfo["protocol_b_ttft"]["mean_ms"]
        # Pure vLLM (100% LLM)
        e2e_table.append(
            {
                "config": f"{tag} (vLLM, 100% LLM)",
                "protocol_a_e2e_ms": round(batch_llm + b4_mean + fl_mean + ple_ms, 2),
                "protocol_b_bs1_e2e_ms": round(bs1_llm + b4_mean + fl_mean + ple_ms, 2),
                "llm_ms_batch": batch_llm,
                "llm_ms_bs1": bs1_llm,
                "ttft_ms_bs1": bs1_ttft,
                "out_tokens": linfo["avg_out_tokens"],
                "parse_ok": linfo["parse_ok_rate"],
            }
        )
        if tau08:
            miss_r = tau08["llm_miss_ratio"]
            hit_r = tau08["cache_hit_ratio"]
            e2e_a = rt_mean + hit_r * (ca_mean + b4_mean + fl_mean + ple_ms) + miss_r * (batch_llm + b4_mean + fl_mean + ple_ms) + tau08["fast_ratio"] * (b4_mean + ple_ms)
            e2e_b = rt_mean + hit_r * (ca_mean + b4_mean + fl_mean + ple_ms) + miss_r * (bs1_llm + b4_mean + fl_mean + ple_ms) + tau08["fast_ratio"] * (b4_mean + ple_ms)
            e2e_table.append(
                {
                    "config": f"{tag} + Cache + Router (τ=0.8)",
                    "protocol_a_e2e_ms": round(e2e_a, 2),
                    "protocol_b_bs1_e2e_ms": round(e2e_b, 2),
                    "llm_ms_batch": round(miss_r * batch_llm, 2),
                    "llm_ms_bs1": round(miss_r * bs1_llm, 2),
                    "ttft_ms_bs1": bs1_ttft,
                    "out_tokens": linfo["avg_out_tokens"],
                    "parse_ok": linfo["parse_ok_rate"],
                }
            )

    summary = {
        "stage1_data_audit": audit,
        "stage2_training": train_reports,
        "stage3_v100_quant_diagnostic": quant,
        "stage4_cache_audit": cache,
        "stage4_router_sweep": router.get("sweep", []),
        "stage5a_recall_csr": recall,
        "stage5b_ranking_d6_d7": ranking,
        "stage5c_llm_latency": llm_lat,
        "stage5c_component_latency": comp_lat,
        "e2e_summary_table": e2e_table,
    }
    (out_dir / "phase6_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Phase 6 实验总结：小模型蒸馏、vLLM 加速、意图缓存与端到端时延压测",
        "",
        "## 一、Stage 1 防泄漏蒸馏数据核验",
        f"- 训练集 / 验证集：`{audit.get('train_rows_kept', 0):,}` / `{audit.get('val_rows_kept', 0):,}`（时间界限无泄漏，`overlap_with_test_sessions = {audit.get('overlap_with_test_sessions', -1)}`）",
        f"- `compact_schema` 无损往返率：`{audit.get('compact_roundtrip_ok', 0)}/{audit.get('compact_roundtrip_total', 0)}`（`{audit.get('compact_roundtrip_rate', 0):.4%}`），平均字符数 `{audit.get('full_chars_mean', 0)}` → `{audit.get('compact_chars_mean', 0)}`（`-{audit.get('char_reduction_pct', 0)}%`）",
        "",
        "## 二、Stage 2 双卡 V100 LoRA SFT 蒸馏结果",
        "| 模型与 Schema | 训练耗时 (s) | 峰值显存 (MiB) | 验证集 `parse_ok` | 平均输出 Token | 品类 EM | 预算 EM | 品牌 F1 | 属性 F1 | 改写词 Char-F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, d in train_reports.items():
        vm = d["val_metrics"]
        lines.append(
            f"| `{tag}` | {d['train_sec']:.1f} | {d['peak_vram_mb']:.0f} | {vm['parse_ok_rate']:.4f} | "
            f"{vm['avg_out_tokens']} | {vm['target_category_em']:.4f} | {vm['budget_exact_match']:.4f} | "
            f"{vm['must_brands_f1']:.4f} | {vm['must_attrs_f1']:.4f} | {vm['rewritten_query_char_f1']:.4f} |"
        )

    lines += [
        "",
        "## 三、Stage 3 V100 (`sm_70`) 量化诊断对照",
        "| 模型 | 后端 | BS=1 Mean (ms) | P50 (ms) | P95 (ms) | 吞吐 (tok/s) | 显存 (MiB) | `parse_ok` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in quant.get("results", []):
        if "error" in r:
            lines.append(f"| `{r['model_tag']}` | `{r['backend']}` | ERROR | — | — | — | — | — |")
        else:
            lines.append(
                f"| `{r['model_tag']}` | `{r['backend']}` | {r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | "
                f"{r['tok_per_sec']} | {r['peak_vram_mb']} | {r['parse_ok_rate']:.4f} |"
            )

    lines += [
        "",
        "## 四、Stage 4 防泄漏意图缓存与三路路由扫描",
        "| `min_freq` | 缓存条目数 | 4K 测试集命中率 | 缓存查询均值 (ms) | P99 (ms) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in cache.items():
        lines.append(
            f"| {v['min_freq']} | {v['cached_entries']:,} | {v['cache_hit_rate']:.2%} | {v['lookup_mean_ms']:.4f} | {v['lookup_p99_ms']:.4f} |"
        )

    lines += [
        "",
        "| 路由阈值 `τ` | 快路径 (`B4+D6`) | 缓存命中 (`<1ms+D7`) | vLLM 调用 (`LLM+D7`) |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for s in router.get("sweep", []):
        lines.append(
            f"| `{s['tau']:.1f}` | {s['fast_ratio']:.2%} | {s['cache_hit_ratio']:.2%} | {s['llm_miss_ratio']:.2%} |"
        )

    lines += [
        "",
        "## 五、Stage 5 效果—时延帕累托总表与双口径延迟拆解",
        "| 配置 | 口径A 批处理均值 (ms/q) | 口径B `BS=1` 端到端均值 (ms/q) | LLM 批处理 (ms/q) | LLM `BS=1` (ms/q) | TTFT `BS=1` (ms) | 输出 Token | `parse_ok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| `7B Teacher (HF, 基线)` | `369.80` | — | — | — | — | — | — |",
        "| `7B Teacher + Router (基线)` | `126.40` | — | — | — | — | — | — |",
    ]
    for e in e2e_table:
        lines.append(
            f"| `{e['config']}` | **{e['protocol_a_e2e_ms']}** | **{e['protocol_b_bs1_e2e_ms']}** | "
            f"{e['llm_ms_batch']} | {e['llm_ms_bs1']} | {e['ttft_ms_bs1']} | {e['out_tokens']} | {e['parse_ok']:.4f} |"
        )

    lines += [
        "",
        "### 单条请求 (`BS=1`) 分环节实测耗时",
        f"- Router: `{rt_mean:.4f} ms` | Cache Lookup: `{ca_mean:.5f} ms` | **B4 Hybrid Retrieval (实测)**: `{b4_mean:.2f} ms` | Three-State Filter/Relax: `{fl_mean:.3f} ms` | PLE Rerank (折算单请求): `{ple_ms:.3f} ms`",
        "",
        "### 召回与约束质量（4K 原生子集）",
        "| 方法 | Recall@50 | HR@50 | 空候选率 | `CSR_strict@10` | `CSR_non_viol@10` | `parse_ok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in recall.items():
        lines.append(
            f"| `{name}` | {m['Recall@50']:.4f} | {m['HR@50']:.4f} | {m['empty_candidate_rate']:.2%} | "
            f"{m['CSR_strict@10']:.2%} | {m['CSR_non_viol@10']:.2%} | {m['parse_ok_rate']:.4f} |"
        )

    if ranking:
        lines += [
            "",
            "### 下游冻结 5 种子 `D6 / D7` 协同精排（主池 `union` = 9,960 行 / 588 混合请求）",
            "| 意图来源 | Student→D7 GAUC | 7B Teacher→D7 GAUC | D6 Base GAUC | `Student - Teacher` ΔGAUC (95% CI, p) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for tag, rp in ranking.items():
            u = rp["union"]
            bt = u["bootstrap"]["student_minus_teacher"]
            lines.append(
                f"| `{tag}` | {u['student_d7']['GAUC']:.4f} | {u['teacher_d7']['GAUC']:.4f} | "
                f"{u['d6_base']['GAUC']:.4f} | `{bt['delta']:+.4f}` (`[{bt['ci'][0]:+.4f}, {bt['ci'][1]:+.4f}]`, p={bt['p']:.4f}) |"
            )

    (out_dir / "phase6_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Summary] Wrote {out_dir / 'phase6_summary.json'} and {out_dir / 'phase6_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
