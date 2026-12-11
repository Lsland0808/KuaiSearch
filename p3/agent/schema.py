#!/usr/bin/env python3
"""Intent Schema JSON definition, robust parser, and fallback regex extractor."""
import json
import re
from typing import Any, Dict, List, Optional, Tuple


STOP_PLACEHOLDERS = {"", "UNKNOWN", "无品牌", "None", "null", "未知", "无"}

INTENT_SYSTEM_PROMPT = (
    "你是电商搜索意图解析专家。给定用户的中文购物查询，请严格输出一个合法 JSON 对象（不要输出任何额外解释或 Markdown 标记），字段如下：\n"
    "{\n"
    '  "complexity": "simple_short" 或 "complex_multi_constraint",\n'
    '  "target_category": "核心商品品类词（字符串，未知留空）",\n'
    '  "scenario_tag": "使用场景或人群标签（如跑步/送礼/学生/冬季，未知留空）",\n'
    '  "budget_min": 数字或null（单位：元）,\n'
    '  "budget_max": 数字或null（单位：元）,\n'
    '  "must_brands": ["用户明确提到的品牌列表，没有则为空数组"],\n'
    '  "must_attrs": ["用户明确要求的硬属性词，如材质/尺码/型号/颜色，没有则为空数组"],\n'
    '  "soft_prefs": ["软偏好或风格修饰词，如透气/显瘦/性价比，没有则为空数组"],\n'
    '  "rewritten_query": "保留核心品类/品牌/属性且利于商品标题匹配的精简检索词（不超过25字）"\n'
    "}\n"
    "严禁编造用户未提及的品牌、型号或价格区间。"
)

TURN_DECISION_SYSTEM_PROMPT = (
    "你是多轮电商搜索规划 Agent。根据用户原始查询、当前意图约束以及上一轮检索结果摘要，决定下一步动作。\n"
    "严格输出一个合法 JSON 对象（不要额外解释）：\n"
    "{\n"
    '  "action": "finish" 或 "hybrid_search" 或 "item_detail_lookup" 或 "relax_and_fallback",\n'
    '  "query_text": "若action为hybrid_search，填写改写/拆解后的新检索词（否则留空）",\n'
    '  "category_hint": "核心类目提示（可选）",\n'
    '  "lookup_indices": [若action为item_detail_lookup，填写要核验的候选序号列表如[0,1,2]，否则[]],\n'
    '  "reason": "不超过20字的简短原因"\n'
    "}\n"
    "规则：若当前候选已较匹配且数量充足请输出finish；若召回偏题或偏少请换词执行hybrid_search；若候选不足且约束过严请执行relax_and_fallback。"
)


def regex_extract_budget(query: str) -> Tuple[Optional[float], Optional[float]]:
    """Deterministic regex fallback for explicit RMB budget constraints."""
    if not query:
        return None, None
    m = re.search(r"(\d+(?:\.\d+)?)\s*[-~到至]\s*(\d+(?:\.\d+)?)\s*(?:元|块|rmb|￥|¥)?", query, re.I)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if 0 < lo <= hi <= 100000:
            return lo, hi
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以内|以下|左右|预算|封顶|以下)", query)
    if m:
        val = float(m.group(1))
        if 0 < val <= 100000:
            if "左右" in m.group(0):
                return round(val * 0.8, 2), round(val * 1.2, 2)
            return 0.0, val
    m = re.search(r"(?:不超过|低于|小于|预算)\s*(\d+(?:\.\d+)?)\s*(?:元|块)?", query)
    if m:
        val = float(m.group(1))
        if 0 < val <= 100000:
            return 0.0, val
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以上|起)", query)
    if m:
        val = float(m.group(1))
        if 0 < val <= 100000:
            return val, None
    return None, None


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly parse a JSON object from LLM text output."""
    if not raw_text:
        return None
    s = raw_text.strip()
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: locate outermost {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _clean_str(val: Any, max_len: int = 40) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s in STOP_PLACEHOLDERS else s[:max_len]


def _clean_str_list(val: Any, max_items: int = 5) -> List[str]:
    if not isinstance(val, list):
        return []
    out = []
    for x in val:
        s = _clean_str(x, max_len=24)
        if s and s not in out:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def _clean_float(val: Any) -> Optional[float]:
    if val is None or val == "" or str(val).lower() in {"null", "none"}:
        return None
    try:
        f = float(val)
        if 0.0 <= f <= 200000.0:
            return f
    except Exception:
        pass
    return None


def parse_intent_schema(raw_text: str, orig_query: str) -> Tuple[Dict[str, Any], int]:
    """Parse LLM raw output into normalized Intent Schema dict + parse_ok flag (1/0)."""
    obj = extract_json_object(raw_text)
    parse_ok = 1 if obj is not None else 0
    if obj is None:
        obj = {}

    bmin = _clean_float(obj.get("budget_min"))
    bmax = _clean_float(obj.get("budget_max"))
    if bmin is None and bmax is None:
        bmin, bmax = regex_extract_budget(orig_query)
    if bmin is not None and bmax is not None and bmin > bmax:
        bmin, bmax = bmax, bmin

    has_budget = 1 if (bmin is not None or bmax is not None) else 0
    must_brands = _clean_str_list(obj.get("must_brands"))
    must_attrs = _clean_str_list(obj.get("must_attrs"))
    soft_prefs = _clean_str_list(obj.get("soft_prefs"))
    target_cat = _clean_str(obj.get("target_category"), max_len=32)
    scenario = _clean_str(obj.get("scenario_tag"), max_len=32)
    rewritten = _clean_str(obj.get("rewritten_query"), max_len=48) or orig_query

    comp = _clean_str(obj.get("complexity"), max_len=32)
    if comp not in {"simple_short", "complex_multi_constraint"}:
        is_complex = (len(orig_query) >= 10) or has_budget or (len(must_attrs) + len(soft_prefs) >= 2)
        comp = "complex_multi_constraint" if is_complex else "simple_short"

    schema = {
        "parse_ok": parse_ok,
        "complexity": comp,
        "target_category": target_cat,
        "scenario_tag": scenario,
        "budget_min": bmin,
        "budget_max": bmax,
        "has_explicit_budget": has_budget,
        "must_brands": must_brands,
        "must_attrs": must_attrs,
        "soft_prefs": soft_prefs,
        "rewritten_query": rewritten,
    }
    return schema, parse_ok


def parse_turn_decision(raw_text: str) -> Tuple[Dict[str, Any], int]:
    """Parse Turn 2/3 planner action JSON."""
    obj = extract_json_object(raw_text)
    if obj is None:
        return {"action": "finish", "query_text": "", "category_hint": "", "lookup_indices": [], "reason": "parse_fallback"}, 0
    action = str(obj.get("action", "finish")).strip()
    if action not in {"finish", "hybrid_search", "item_detail_lookup", "relax_and_fallback"}:
        action = "finish"
    raw_idx = obj.get("lookup_indices", [])
    lookup_indices = []
    if isinstance(raw_idx, list):
        for x in raw_idx[:10]:
            try:
                lookup_indices.append(int(x))
            except Exception:
                pass
    return {
        "action": action,
        "query_text": _clean_str(obj.get("query_text"), max_len=48),
        "category_hint": _clean_str(obj.get("category_hint"), max_len=32),
        "lookup_indices": lookup_indices,
        "reason": _clean_str(obj.get("reason"), max_len=40),
    }, 1
