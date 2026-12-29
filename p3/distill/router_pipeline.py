#!/usr/bin/env python3
"""Stage 4b: Train-only Complexity Router + Intent Cache + vLLM 3-Way Routing Engine."""
import argparse
import json
import sys
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/distill"))

from intent_cache import TrainOnlyIntentCache

_PRICE_RE = re.compile(r"\d+\s*(?:元|块|以内|以下|以上|左右|预算|[-~到至]\s*\d+)", re.I)
_MODIFIER_RE = re.compile(
    r"(?:女|男|儿童|学生|秋冬|夏季|透气|加厚|防水|无线|蓝牙|新款|正品|官方|送礼|家用|户外|显瘦|大码)"
)


def extract_router_features(df_sess: pd.DataFrame) -> np.ndarray:
    """Fast (<0.5ms) request-side features identical to p3/eval/complexity_router.py (zero LLM/transformers import)."""
    feats = []
    for q, hlen in zip(df_sess["query"].fillna(""), df_sess["hist_len"]):
        q_s = str(q).strip()
        n_char = len(q_s)
        n_space = q_s.count(" ")
        has_num = 1.0 if re.search(r"\d", q_s) else 0.0
        has_price = 1.0 if _PRICE_RE.search(q_s) else 0.0
        n_mod = float(len(_MODIFIER_RE.findall(q_s)))
        is_cold = 1.0 if int(hlen) < 3 else 0.0
        feats.append([n_char, n_space, has_num, has_price, n_mod, np.log1p(int(hlen)), is_cold])
    return np.asarray(feats, dtype=np.float32)


def fit_train_only_router(
    train_parquet: Path,
    seed: int = 42,
) -> Tuple[StandardScaler, LogisticRegression]:
    """Fit Complexity Router strictly on Phase 3-4 train sessions (time_index <= q0.9)."""
    tr_df = pd.read_parquet(
        train_parquet,
        columns=[
            "session_id",
            "time_index",
            "query",
            "recently_clicked_item_ids",
            "query_complexity",
            "user_activity",
        ],
    )
    cut = float(tr_df["time_index"].quantile(0.9))
    tr_sess = tr_df.drop_duplicates(subset=["session_id"]).copy()
    tr_sess = tr_sess[tr_sess["time_index"] <= cut].reset_index(drop=True)
    tr_sess["hist_len"] = [
        len(x) if x is not None else 0 for x in tr_sess["recently_clicked_item_ids"]
    ]
    y_tr = (
        (tr_sess["query_complexity"] == "complex_multi_constraint")
        | (tr_sess["user_activity"] == "cold_start")
    ).astype(int).to_numpy()
    X_tr = extract_router_features(tr_sess)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    return scaler, clf


def score_test_sessions(
    scaler: StandardScaler,
    clf: LogisticRegression,
    test_rank_parquet: Path,
    test_sessions_parquet: Path,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Return test_sessions aligned DataFrame with p_complex probabilities."""
    rk = pd.read_parquet(
        test_rank_parquet,
        columns=["session_id", "query", "recently_clicked_item_ids"],
    )
    rk_sess = rk.drop_duplicates(subset=["session_id"]).copy()
    rk_sess["hist_len"] = [
        len(x) if x is not None else 0 for x in rk_sess["recently_clicked_item_ids"]
    ]
    hist_map = dict(zip(rk_sess["session_id"].astype(int), rk_sess["hist_len"].astype(int)))

    ts = pd.read_parquet(test_sessions_parquet, columns=["session_id", "query", "query_complexity"]).copy()
    ts["hist_len"] = [hist_map.get(int(s), 0) for s in ts["session_id"]]
    X_te = extract_router_features(ts)
    probs = clf.predict_proba(scaler.transform(X_te))[:, 1]
    ts["p_complex"] = probs
    return ts, probs


def assign_three_way_routes(
    session_df: pd.DataFrame,
    cache: TrainOnlyIntentCache,
    tau: float,
) -> List[str]:
    """Assign each session to one of: 'fast' | 'cache_hit' | 'llm_miss'."""
    routes: List[str] = []
    for p, q in zip(session_df["p_complex"], session_df["query"].fillna("")):
        if float(p) < tau:
            routes.append("fast")
        elif cache.lookup(q) is not None:
            routes.append("cache_hit")
        else:
            routes.append("llm_miss")
    assert len(routes) == len(session_df), "route assignment length mismatch"
    return routes


def summarize_route_counts(routes: List[str]) -> Dict:
    n = len(routes)
    n_fast = sum(1 for r in routes if r == "fast")
    n_hit = sum(1 for r in routes if r == "cache_hit")
    n_miss = sum(1 for r in routes if r == "llm_miss")
    assert n_fast + n_hit + n_miss == n, "3-way route conservation failed"
    return {
        "total": n,
        "fast_n": n_fast,
        "cache_hit_n": n_hit,
        "llm_miss_n": n_miss,
        "fast_ratio": round(n_fast / max(n, 1), 4),
        "cache_hit_ratio": round(n_hit / max(n, 1), 4),
        "llm_miss_ratio": round(n_miss / max(n, 1), 4),
        "complex_cache_hit_rate": round(n_hit / max(n_hit + n_miss, 1), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-parquet", default="data/processed/agent_subset_train.parquet")
    parser.add_argument("--test-rank", default="data/processed/agent_subset_test_rank.parquet")
    parser.add_argument("--test-sessions", default="data/processed/agent_subset_test_sessions.parquet")
    parser.add_argument("--cache-json", default="runs/phase6_distill/cache/train_intent_cache.json")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.0, 0.5, 0.8, 0.9, 1.0])
    parser.add_argument("--out-json", default="runs/phase6_distill/reports/router_sweep.json")
    args = parser.parse_args()

    scaler, clf = fit_train_only_router(Path(args.train_parquet))
    ts, _ = score_test_sessions(scaler, clf, Path(args.test_rank), Path(args.test_sessions))
    cache = TrainOnlyIntentCache.load(Path(args.cache_json))

    sweep = []
    routes_by_tau = {}
    for tau in args.thresholds:
        routes = assign_three_way_routes(ts, cache, tau)
        cnts = summarize_route_counts(routes)
        cnts["tau"] = tau
        sweep.append(cnts)
        routes_by_tau[f"{tau:.2f}"] = routes
        print(
            f"[Stage 4b Router tau={tau:.2f}] fast={cnts['fast_ratio']:.2%}, "
            f"cache_hit={cnts['cache_hit_ratio']:.2%}, llm_miss={cnts['llm_miss_ratio']:.2%}",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "cache_meta": cache.meta,
                "thresholds": args.thresholds,
                "sweep": sweep,
                "session_ids": ts["session_id"].astype(int).tolist(),
                "p_complex": [round(float(x), 6) for x in ts["p_complex"].tolist()],
                "routes_by_tau": routes_by_tau,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
