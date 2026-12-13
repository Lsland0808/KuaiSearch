"""Constrained local Qwen proposer. Guard produces aggregates only."""

import json, re
import numpy as np
from engine import baseline, digest, prompts, save, read
from gates import decide, pick, utility, paired

RULES = {
    "intent": [
        "",
        "\n只保留核心品类与明确属性，改写去掉营销词、预算词和重复修饰。",
        "\n口语价格上限只填最高预算；商品型号、规格和数量不能当作预算。",
        "\n改写保留原查询的型号和品牌，不扩充同义词；将场景和人群移入软偏好。",
        "\n品类不确定时留空，硬约束只记录明确要求，避免将描述性偏好误判为硬约束。",
    ],
    "planning": [
        "",
        "\n已有足够匹配时立即finish，避免重复搜索。",
        "\n缺少匹配时先保留品牌和品类做一次简短的hybrid_search。",
        "\n价格缺失且候选过少时优先relax_and_fallback，不要重复查询。",
    ],
    "w_bm25": [0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7],
    "rrf_k": [20, 40, 60, 80, 100],
    "max_turns": [2, 3, 4],
    "early_stop_min_strict": [8, 12, 15, 20, 25],
    "min_keep": [3, 5, 8, 12],
    "relax_price_ratio": [0.1, 0.15, 0.2, 0.25, 0.3],
}


def bloat(h):
    return max(0, sum(map(len, prompts(h))) / sum(map(len, prompts(baseline()))) - 1)


def diagnose(df):
    out = {
        "F1_miss": (df.R50 == 0).sum(),
        "F2_reference_diff": df.parse_diff.sum(),
        "F3_relaxed_miss": ((df.relax > 0) & (df.R50 == 0)).sum(),
        "F4_extra_turn_miss": ((df.turns > 1) & (df.R50 == 0)).sum(),
    }
    if "G" in df:
        out["F5_hit_low_auc"] = ((df.W > 0) & (df.G < 0.5) & (df.R50 > 0)).sum()
    return {k: int(v) for k, v in out.items()}


def propose(rt, group, t, h, report, history):
    fields = {
        "prompt_only": ["intent", "planning"],
        "retrieval_only": ["rrf_k", "w_bm25", "min_keep", "relax_price_ratio"],
    }.get(group, list(RULES))
    menu = [(k, v) for k in fields for v in RULES[k] if v != h[k]]
    prior = (
        []
        if group in ("no_history", "naive")
        else [
            [r["changes"], round(r.get("delta", {}).get("J", 0), 5), r["reason"]]
            for step in history
            for r in step["trials"]
        ]
    )
    limit = 2 if t <= 2 else 1
    prompt = f"""你是电商检索工作流优化器。根据错误统计和历史选择三个不同补丁，分别优化召回、约束、效率。
第{t}轮。避免重复尝试已拒绝的改动。当前配置 {h}
失败统计 {report}
历史(改动,收益,判决) {prior}
可选改动(编号从0开始) {list(enumerate(menu))}
每个补丁采用1到{limit}个不同字段的改动。仅输出三个编号数组组成的JSON数组，如[[0],[1],[2]]。"""
    raw = rt.generate(
        None, [[dict(role="user", content=prompt)]], 1, 4096, 96, "Proposer"
    )[0][0]
    try:
        proposals = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
        if not isinstance(proposals, list):
            proposals = []
    except ValueError:
        proposals = []
    result = []
    for i in range(3):
        indices = proposals[i] if i < len(proposals) else None
        patch = {}
        if (
            isinstance(indices, list)
            and 1 <= len(indices) <= limit
            and all(type(j) == int and 0 <= j < len(menu) for j in indices)
        ):
            patch = dict(menu[j] for j in indices)
            if len(patch) != len(indices):
                patch = {}
        result.append(patch)
    return dict(parent=digest(h), raw=raw, changes=result)


def audit(h, patch, seen, queries, t):
    if not patch or len(patch) > (2 if t <= 2 else 1):
        return "invalid"
    if any(k not in RULES or v not in RULES[k] or v == h[k] for k, v in patch.items()):
        return "invalid"
    child = {**h, **patch}
    if digest(child) in seen:
        return "duplicate"
    seen.add(digest(child))
    if max(map(len, prompts(child))) > 900:
        return "too-long"
    for rule in [v for v in patch.values() if isinstance(v, str) and v]:
        if re.search(r"\d{5,}", rule) or any(
            rule.strip() == q or any(q[j : j + 12] in rule for j in range(len(q) - 11))
            for q in queries
        ):
            return "leakage"
    return ""


def evolve(rt, group, queries):
    p = rt.root / group
    p.mkdir(exist_ok=True)
    state = p / "history.json"
    history = read(state) if state.exists() else []
    cfg = rt.conf
    gate = cfg["gate"]
    split = "evolve" if group in ["naive", "no_guard"] else "guard"
    ref = rt.score(baseline(), split)

    def score(df, h):
        return utility(
            df, ref, bloat(h), slice(None), group, gate["cost"], gate["bloat"]
        )

    for t in range(len(history) + 1, cfg["rounds"] + 1):
        if len(history) >= cfg["patience"] and not any(
            x["accepted"] for x in history[-cfg["patience"] :]
        ):
            break
        h = history[-1]["version"] if history else baseline()
        save(
            rt.root / "status.json",
            dict(stage="evolve", group=group, round=t, parent=digest(h)),
        )
        print("EVOLVE", group, t, h)
        evo = rt.score(h, "evolve")
        synth = rt.score(h, "synthetic")
        report = dict(real=diagnose(evo), synthetic=diagnose(synth))
        if group == "no_rank":
            report["real"].pop("F5_hit_low_auc", None)
        old = rt.score(h, split)
        prev = score(old, h)
        proposal = p / f"proposal_{t}.json"
        if not proposal.exists():
            save(proposal, propose(rt, group, t, h, report, history))
        plan = read(proposal)
        assert plan["parent"] == digest(h)
        trials = []
        seen = set()
        for i, patch in enumerate(plan["changes"]):
            reason = audit(h, patch, seen, queries, t)
            record = dict(id=i, changes=patch, reason=reason)
            trials.append(record)
            if reason:
                continue
            child = {**h, **patch}
            new = rt.score(child, split)
            trial = score(new, child)
            ci = (
                paired(new, old, ref, bloat(child), bloat(h), gate["bootstrap"], group)
                if group != "naive"
                else {}
            )
            reason = decide(old, new, prev, trial, ci, group, gate)
            record.update(
                reason=reason,
                score=trial,
                delta={k: trial[k] - prev[k] for k in trial},
                ci=ci.get("J"),
                parse=new.ok.mean(),
                empty=new["empty"].mean(),
            )
            print(group, t, i, patch, reason, record["delta"])
        winner = pick(trials)
        if winner:
            winner["reason"] = "accepted"
            h = {**h, **winner["changes"]}
        selected = rt.score(h, split)
        evolved = rt.score(h, "evolve")
        history.append(
            dict(
                round=t,
                version=h,
                accepted=bool(winner),
                diagnostics=report,
                trials=trials,
                parent_score=prev,
                selection=score(selected, h),
                evolve=utility(
                    evolved,
                    rt.score(baseline(), "evolve"),
                    bloat(h),
                    slice(None),
                    group,
                ),
                tokens=evolved.tokens.mean(),
                ms=evolved.ms.mean(),
            )
        )
        save(state, history)
    return history[-1]["version"]


def sensitivity(history):
    """Replay stored alternatives only. Does not select a version or query test data."""
    out = []
    for weight, cost in [(0.20, 0.03), (0.50, 0.03), (0.35, 0.015), (0.35, 0.06)]:
        changed = total = 0
        for step in history:
            rows = [
                r
                for r in step["trials"]
                if "score" in r and r["reason"] != "invalid-output"
            ]
            if len(rows) < 2:
                continue

            def best(g, c):
                def value(row):
                    m = row["score"]
                    growth = max(0, m["C"] - 1)
                    length_penalty = m["J"] - 0.03 * growth - m["U"]
                    return (
                        (1 - g) * (0.4 * m["R"] + 0.25 * m["S"]) / 0.65
                        + g * m["G"]
                        - c * growth
                        - length_penalty
                    )

                return max(rows, key=value)["id"]

            total += 1
            changed += int(best(weight, cost) != best(0.35, 0.03))
        out.append(dict(rank_weight=weight, cost=cost, changed=changed, rounds=total))
    return out
