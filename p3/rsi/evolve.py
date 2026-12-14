"""Constrained local Qwen proposer. Guard produces aggregates only."""

import json
import random
import re
from collections import Counter
from itertools import combinations

from gates import decide, paired, pick, utility
from rsi_common import baseline, digest, prompts, read, save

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
    "w_bm25": [i / 100 for i in range(20, 71, 5)],
    "rrf_k": list(range(20, 101, 10)),
    "max_turns": [2, 3, 4],
    "early_stop_min_strict": [8, 10, 12, 15, 18, 20, 22, 25],
    "min_keep": list(range(3, 13)),
    "relax_price_ratio": [i / 1000 for i in range(100, 301, 25)],
}
RULES["intent"].extend(
    "\n" + x
    for x in [
        "保留完整品牌和系列名，系列名不要当成独立品牌。",
        "品牌之间有或字时分别列出，去掉重复品牌。",
        "兼容某款设备的配件以配件为品类，设备品牌不要当作配件品牌。",
        "保留型号中的字母、数字及连字符，型号按原文检索。",
        "把容量和计量单位一起保留在改写词中。",
        "尺码和颜色有明确要求时分别列为硬属性。",
        "只把明确的材质要求列为硬属性，触感描述放入软偏好。",
        "适用人群单独记录，避免重复拼入品类。",
        "有使用场景时保留场景描述，避免自行推断商品类别。",
        "对明确的价格区间同时填写上下界，统一换算为元。",
        "只给预算下限时保持上限为空。",
        "便宜和性价比属于偏好，不能凭此推断价格。",
        "多件装的数量和单件规格分别保留，不要相乘后改写。",
        "否定的品牌或属性不要放入正向必需列表。",
        "保留查询中的专业缩写和英文商品名，不做翻译。",
        "优先保留具体子品类，删除重复的上级品类词。",
        "短查询已有确切商品名时沿用原词，不补充场景。",
        "礼物用途放入场景，收礼人的身份不要当作商品名。",
        "将改写排列为品牌、型号、核心品类、关键规格。",
        "多个属性有优先级时只把必须满足的属性列入硬约束。",
    ]
)
RULES["planning"].extend(
    "\n" + x
    for x in [
        "严格命中数为零时，先用原始品类检索一次。",
        "召回不足时将检索词缩短为品牌和商品名。",
        "型号明确时优先用原型号发起检索。",
        "无品牌时只用核心品类和关键规格进行补检。",
        "第一次改写无结果时尝试原查询，不重复改写词。",
        "已有严格匹配时优先保留，不主动放宽预算。",
        "候选价格未知且预算明确时优先查询商品详情。",
        "品牌不明确时不要在下一轮检索词中补入猜测的品牌。",
        "属性冲突时先移除软偏好词再检索。",
        "未找到严格匹配时仅去除场景词后再搜。",
        "配件类查询增加适配型号进行补检。",
        "检索词与上一轮完全相同时改用回退策略。",
        "候选充足且无明确约束时直接结束。",
        "无新增候选且已执行回退时立即结束。",
        "仅当详情能核验硬约束时调用详情工具。",
        "最后一轮避免发起需要后续验证的详情查询。",
        "价格区间严格时先保留区间内候选，不扩大价格范围。",
        "存在多种规格时用用户指定的规格补检一次。",
        "查询缺少品类且检索为空时使用原词回退。",
        "已有多个品牌匹配时避免重复发起品牌搜索。",
        "仅场景不匹配时保留符合硬约束的结果并结束。",
    ]
)


def fields_for(group):
    return {
        "prompt_only": ["intent", "planning"],
        "retrieval_only": ["rrf_k", "w_bm25", "min_keep", "relax_price_ratio"],
    }.get(group, list(RULES))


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
    fields = fields_for(group)
    menu = [(k, v) for k in fields for v in RULES[k] if v != h[k]]
    prior = (
        []
        if group in ("no_history", "naive")
        else [
            [r["changes"], round(r.get("delta", {}).get("J", 0), 5), r["reason"]]
            for step in history[-3:]
            for r in step["trials"]
        ]
    )
    limit = 2 if t <= rt.conf["pair_rounds"] else 1
    prompt = f"""你是电商检索工作流优化器。根据错误统计和历史选择三个不同补丁，分别优化召回、约束、效率。
第{t}轮。避免重复尝试已拒绝的改动。当前配置 {h}
失败统计 {report}
历史(改动,收益,判决) {prior}
可选改动(编号从0开始) {list(enumerate(menu))}
每个补丁采用1到{limit}个不同字段的改动。仅输出三个编号数组组成的JSON数组，如[[0],[1],[2]]。"""
    raw = rt.generate(
        None, [[dict(role="user", content=prompt)]], 1, 8192, 96, "Proposer"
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


def audit(h, patch, seen, queries, t, group="rrsi", pair_rounds=6):
    if not patch or len(patch) > (2 if t <= pair_rounds else 1):
        return "invalid"
    if any(
        k not in fields_for(group)
        or type(v) is not type(h[k])
        or v not in RULES[k]
        or v == h[k]
        for k, v in patch.items()
    ):
        return "invalid"
    child = {**h, **patch}
    if digest(child) in seen:
        return "duplicate"
    if max(map(len, prompts(child))) > 900:
        return "too-long"
    for rule in [v for v in patch.values() if isinstance(v, str) and v]:
        if re.search(r"\d{5,}", rule) or any(
            rule.strip() == q or any(q[j : j + 12] in rule for j in range(len(q) - 11))
            for q in queries
        ):
            return "leakage"
    seen.add(digest(child))
    return ""


def build_plan(rt, group, t, h, report, history, queries):
    cfg = rt.conf
    raw = propose(rt, group, t, h, report, history)
    seen = {digest(baseline())}
    counts = Counter()
    for step in history:
        for row in step["trials"]:
            seen.add(row["child"])
            counts.update(row["changes"].items())
    choices, rejected = [], []

    def add(patch, source):
        reason = audit(h, patch, seen, queries, t, group, cfg["pair_rounds"])
        if reason:
            if source == "qwen":
                rejected.append(dict(changes=patch, reason=reason))
            return False
        choices.append(dict(changes=patch, source=source, child=digest({**h, **patch})))
        counts.update(patch.items())
        return True

    for patch in raw["changes"]:
        add(patch, "qwen")
    rng = random.Random(cfg["seed"] + t)
    singles = [{k: v} for k in fields_for(group) for v in RULES[k] if h[k] != v]
    pairs = []
    if t <= cfg["pair_rounds"]:
        pairs = [
            {**a, **b} for a, b in combinations(singles, 2) if a.keys() != b.keys()
        ]
    for pool in [singles, pairs]:
        rng.shuffle(pool)

    def rarity(patch):
        return sum(counts[k, v] for k, v in patch.items())

    for slot in range(cfg["candidates"] - len(choices)):
        pools = [pairs, singles] if slot == 1 else [singles, pairs]
        source = "explore" if slot < 2 else "refill"
        if not any(
            add(patch, source) for pool in pools for patch in sorted(pool, key=rarity)
        ):
            break
    return dict(
        parent=digest(h),
        raw=raw.get("raw"),
        rejected=rejected,
        choices=choices,
        exhausted=len(choices) < cfg["candidates"],
    )


def coverage(history, group):
    rows = [x for step in history for x in step["trials"]]
    rejects = [x for step in history for x in step["rejected"]]
    sources = Counter(r["source"] for r in rows)
    duplicates = sum(x["reason"] == "duplicate" for x in rejects)
    n = len(rows)
    raw = len(rejects) + sources["qwen"]
    accepted = sum(step["accepted"] for step in history)
    return dict(
        raw_qwen=raw,
        duplicates=duplicates,
        duplicate_rate=duplicates / max(raw, 1),
        sources=dict(sources),
        refills=sources["refill"],
        refill_rate=sources["refill"] / max(n, 1),
        evaluated=n,
        unique=len({r["child"] for r in rows}),
        accepted=accepted,
        acceptance_rate=accepted / max(n, 1),
        field_coverage={
            k: len({r["changes"][k] for r in rows if k in r["changes"]}) / len(RULES[k])
            for k in fields_for(group)
        },
    )


def evolve(rt, group, queries):
    if (rt.root / "locked.json").exists():
        raise PermissionError("Evolution already frozen")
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
        if history and history[-1]["exhausted"] and not history[-1]["accepted"]:
            break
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
            save(proposal, build_plan(rt, group, t, h, report, history, queries))
        plan = read(proposal)
        if plan["parent"] != digest(h) or len(plan["choices"]) > cfg["candidates"]:
            raise ValueError("Stale or oversized proposal")
        trials = []
        seen = {digest(baseline())} | {
            r["child"] for step in history for r in step["trials"]
        }
        for i, choice in enumerate(plan["choices"]):
            patch = choice["changes"]
            child = {**h, **patch}
            reason = audit(h, patch, seen, queries, t, group, cfg["pair_rounds"])
            if reason or digest(child) != choice["child"]:
                raise ValueError(f"Invalid saved proposal: {reason or 'hash'}")
            record = dict(id=i, **choice)
            trials.append(record)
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
                parent=plan["parent"],
                rejected=plan["rejected"],
                exhausted=plan["exhausted"],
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
    summary = coverage(history, group)
    if history[-1]["exhausted"] and not history[-1]["accepted"]:
        summary["stop"] = "exhausted"
    elif len(history) >= cfg["rounds"]:
        summary["stop"] = "round_limit"
    else:
        summary["stop"] = "patience"
    save(p / "coverage.json", summary)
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

            def best(g, c, rows=rows):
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
