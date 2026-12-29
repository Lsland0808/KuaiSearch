#!/usr/bin/env python3
"""Stage 4a: Strictly train-only normalized query intent cache with anti-leakage assertions."""
import argparse
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd


_WS_RE = re.compile(r"\s+")


def normalize_query(q: str) -> str:
    """NFKC full/half-width normalization + lowercase + collapse whitespace."""
    if q is None:
        return ""
    s = unicodedata.normalize("NFKC", str(q)).strip().lower()
    s = _WS_RE.sub(" ", s)
    return s


class TrainOnlyIntentCache:
    """In-memory hash cache built STRICTLY from train split (never val or test)."""

    def __init__(self, entries: Dict[str, Dict], meta: Dict):
        self.entries = entries
        self.meta = meta

    @classmethod
    def build_from_train_jsonl(
        cls,
        train_jsonl: Path,
        test_sessions_parquet: Path,
        min_freq: int = 1,
    ) -> "TrainOnlyIntentCache":
        test_df = pd.read_parquet(test_sessions_parquet, columns=["session_id"])
        test_sids: Set[int] = set(int(x) for x in test_df["session_id"].unique())

        source_sids: Set[int] = set()
        freq: Counter = Counter()
        # For each normalized query, pick the most frequent serialized intent JSON
        intent_votes: Dict[str, Counter] = defaultdict(Counter)

        with open(train_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                sid = int(rec["session_id"])
                if sid in test_sids:
                    raise ValueError(f"LEAKAGE DETECTED: train session_id {sid} appears in test set!")
                source_sids.add(sid)
                nq = normalize_query(rec["query"])
                if not nq:
                    continue
                freq[nq] += 1
                intent_json = json.dumps(rec["intent"], ensure_ascii=False, sort_keys=True)
                intent_votes[nq][intent_json] += 1

        if not source_sids.isdisjoint(test_sids):
            raise ValueError("LEAKAGE DETECTED: cache source sessions overlap test sessions!")

        entries: Dict[str, Dict] = {}
        for nq, cnt in freq.items():
            if cnt < min_freq:
                continue
            best_json, _ = intent_votes[nq].most_common(1)[0]
            entries[nq] = json.loads(best_json)

        meta = {
            "source_train_jsonl": str(train_jsonl),
            "source_sessions": len(source_sids),
            "overlap_with_test_sessions": 0,
            "min_freq": min_freq,
            "unique_normalized_queries": len(freq),
            "cached_entries": len(entries),
        }
        return cls(entries, meta)

    def lookup(self, query: str) -> Optional[Dict]:
        nq = normalize_query(query)
        return self.entries.get(nq)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"meta": self.meta, "entries": self.entries}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "TrainOnlyIntentCache":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["entries"], d["meta"])

    def evaluate_on_test(self, test_sessions_parquet: Path) -> Tuple[Dict, Dict[int, Optional[Dict]]]:
        tdf = pd.read_parquet(test_sessions_parquet, columns=["session_id", "query"])
        hits = 0
        lat_us = []
        cached_by_sid: Dict[int, Optional[Dict]] = {}
        # Run lookup with timing
        for sid, q in zip(tdf["session_id"], tdf["query"].fillna("")):
            t0 = time.perf_counter()
            val = self.lookup(q)
            lat_us.append((time.perf_counter() - t0) * 1e6)
            if val is not None:
                hits += 1
            cached_by_sid[int(sid)] = val

        n = len(tdf)
        arr = np.asarray(lat_us, dtype=np.float64)
        stats = {
            **self.meta,
            "test_queries": n,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / max(n, 1), 5),
            "lookup_mean_ms": round(float(np.mean(arr) / 1000.0), 5),
            "lookup_p50_ms": round(float(np.percentile(arr, 50) / 1000.0), 5),
            "lookup_p95_ms": round(float(np.percentile(arr, 95) / 1000.0), 5),
            "lookup_p99_ms": round(float(np.percentile(arr, 99) / 1000.0), 5),
        }
        return stats, cached_by_sid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", default="runs/phase6_distill/data/full_schema_train.jsonl")
    parser.add_argument("--test-sessions", default="data/processed/agent_subset_test_sessions.parquet")
    parser.add_argument("--out-dir", default="runs/phase6_distill/cache")
    parser.add_argument("--min-freq", type=int, default=1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audits = {}
    for mf in (1, 2):
        cache = TrainOnlyIntentCache.build_from_train_jsonl(
            Path(args.train_jsonl), Path(args.test_sessions), min_freq=mf
        )
        stats, _ = cache.evaluate_on_test(Path(args.test_sessions))
        audits[f"min_freq_{mf}"] = stats
        if mf == args.min_freq:
            cache.save(out_dir / "train_intent_cache.json")
        print(
            f"[Stage 4a Cache min_freq={mf}] entries={stats['cached_entries']:,}, "
            f"hit_rate={stats['cache_hit_rate']:.2%} ({stats['cache_hits']}/{stats['test_queries']}), "
            f"lookup_mean={stats['lookup_mean_ms']:.4f}ms, P99={stats['lookup_p99_ms']:.4f}ms",
            flush=True,
        )

    (out_dir / "cache_audit.json").write_text(
        json.dumps(audits, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
