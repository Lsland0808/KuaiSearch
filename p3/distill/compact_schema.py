#!/usr/bin/env python3
"""Compact Intent Schema definition and lossless round-trip conversion."""
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "p3/agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "p3/agent"))

from schema import (
    INTENT_SYSTEM_PROMPT,
    _clean_float,
    _clean_str,
    _clean_str_list,
    extract_json_object,
    regex_extract_budget,
)

COMPACT_INTENT_SYSTEM_PROMPT = (
    "你是电商搜索意图解析器。仅输出紧凑JSON，无解释无空白。"
    "键:c(0简单/1复杂),cat(品类),sc(场景),b([min,max]元),br(品牌列表),at(硬属性列表),sp(软偏好列表),rq(检索词)。"
    "空字段与null省略，严禁编造。"
)

FULL_SCHEMA_FIELDS = (
    "complexity",
    "target_category",
    "scenario_tag",
    "budget_min",
    "budget_max",
    "must_brands",
    "must_attrs",
    "soft_prefs",
    "rewritten_query",
)


def to_full_target_json(intent: Dict[str, Any]) -> str:
    """Serialize standard 9-field teacher intent dict to full_schema JSON string."""
    obj = {
        "complexity": intent.get("complexity", "simple_short"),
        "target_category": intent.get("target_category", "") or "",
        "scenario_tag": intent.get("scenario_tag", "") or "",
        "budget_min": intent.get("budget_min", None),
        "budget_max": intent.get("budget_max", None),
        "must_brands": list(intent.get("must_brands") or []),
        "must_attrs": list(intent.get("must_attrs") or []),
        "soft_prefs": list(intent.get("soft_prefs") or []),
        "rewritten_query": intent.get("rewritten_query", "") or "",
    }
    return json.dumps(obj, ensure_ascii=False)


def _compact_num(val: Any) -> Any:
    if val is None:
        return None
    f = float(val)
    return int(f) if f.is_integer() else round(f, 2)


def to_compact_schema(intent: Dict[str, Any]) -> Dict[str, Any]:
    """Convert standard Intent Schema dict to compact short-key dict (omitting empties)."""
    out: Dict[str, Any] = {
        "c": 1 if intent.get("complexity") == "complex_multi_constraint" else 0
    }
    cat = _clean_str(intent.get("target_category"), max_len=32)
    if cat:
        out["cat"] = cat
    sc = _clean_str(intent.get("scenario_tag"), max_len=32)
    if sc:
        out["sc"] = sc
    bmin = _clean_float(intent.get("budget_min"))
    bmax = _clean_float(intent.get("budget_max"))
    if bmin is not None or bmax is not None:
        out["b"] = [_compact_num(bmin), _compact_num(bmax)]
    br = _clean_str_list(intent.get("must_brands"))
    if br:
        out["br"] = br
    at = _clean_str_list(intent.get("must_attrs"))
    if at:
        out["at"] = at
    sp = _clean_str_list(intent.get("soft_prefs"))
    if sp:
        out["sp"] = sp
    rq = _clean_str(intent.get("rewritten_query"), max_len=48)
    if rq:
        out["rq"] = rq
    return out


def to_compact_target_json(intent: Dict[str, Any]) -> str:
    """Serialize compact intent dict with zero redundant whitespace."""
    return json.dumps(to_compact_schema(intent), ensure_ascii=False, separators=(",", ":"))


def from_compact_schema(raw_text: str, orig_query: str) -> Tuple[Dict[str, Any], int]:
    """Losslessly parse compact short-key JSON back into the canonical Intent Schema dict."""
    obj = extract_json_object(raw_text)
    parse_ok = 1 if obj is not None else 0
    if obj is None:
        obj = {}

    bmin: Any = None
    bmax: Any = None
    raw_b = obj.get("b")
    if isinstance(raw_b, (list, tuple)) and len(raw_b) >= 2:
        bmin = _clean_float(raw_b[0])
        bmax = _clean_float(raw_b[1])
    elif isinstance(raw_b, (list, tuple)) and len(raw_b) == 1:
        bmax = _clean_float(raw_b[0])
    else:
        bmin = _clean_float(obj.get("budget_min"))
        bmax = _clean_float(obj.get("budget_max"))

    if bmin is None and bmax is None:
        bmin, bmax = regex_extract_budget(orig_query)
    if bmin is not None and bmax is not None and bmin > bmax:
        bmin, bmax = bmax, bmin

    has_budget = 1 if (bmin is not None or bmax is not None) else 0
    must_brands = _clean_str_list(obj.get("br") if "br" in obj else obj.get("must_brands"))
    must_attrs = _clean_str_list(obj.get("at") if "at" in obj else obj.get("must_attrs"))
    soft_prefs = _clean_str_list(obj.get("sp") if "sp" in obj else obj.get("soft_prefs"))
    target_cat = _clean_str(obj.get("cat") if "cat" in obj else obj.get("target_category"), max_len=32)
    scenario = _clean_str(obj.get("sc") if "sc" in obj else obj.get("scenario_tag"), max_len=32)
    raw_rq = obj.get("rq") if "rq" in obj else obj.get("rewritten_query")
    rewritten = _clean_str(raw_rq, max_len=48) or orig_query

    raw_c = obj.get("c") if "c" in obj else obj.get("complexity")
    if raw_c in (1, "1", True, "complex_multi_constraint"):
        comp = "complex_multi_constraint"
    elif raw_c in (0, "0", False, "simple_short"):
        comp = "simple_short"
    else:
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


def get_system_prompt(schema_mode: str) -> str:
    if schema_mode == "full":
        return INTENT_SYSTEM_PROMPT
    if schema_mode == "compact":
        return COMPACT_INTENT_SYSTEM_PROMPT
    raise ValueError(f"Unknown schema_mode: {schema_mode}")


def parse_by_mode(raw_text: str, orig_query: str, schema_mode: str) -> Tuple[Dict[str, Any], int]:
    if schema_mode == "compact":
        return from_compact_schema(raw_text, orig_query)
    if schema_mode == "full":
        from schema import parse_intent_schema
        return parse_intent_schema(raw_text, orig_query)
    raise ValueError(f"Unknown schema_mode: {schema_mode}")
