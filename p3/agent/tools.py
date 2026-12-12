#!/usr/bin/env python3
"""4 Standard Tools for Frontend Agentic Search + Three-State Constraint Verification + 3-Level Relax-and-Fallback."""
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bm25s
import faiss
import jieba
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from schema import STOP_PLACEHOLDERS


class CatalogBackend:
    """In-memory catalog metadata + shared BM25s & BGE-ft Faiss hybrid retrieval backend."""

    def __init__(self, cfg: Dict[str, Any], load_retrievers: bool = True, device: str = "cuda:0"):
        self.cfg = cfg
        self.proc_dir = Path(cfg["paths"]["processed_dir"])
        self.indices_dir = Path(cfg["paths"]["indices_dir"])
        self.device = device if torch.cuda.is_available() else "cpu"

        t0 = time.time()
        print("[CatalogBackend] Loading 6.63M items metadata...", flush=True)
        tbl = pq.read_table(
            self.proc_dir / "items_enriched.parquet",
            columns=[
                "item_id",
                "item_title",
                "brand_name",
                "seller_name",
                "category_level1_name",
                "category_level2_name",
                "category_level3_name",
                "price_median_yuan",
                "price_missing",
                "item_popularity",
            ],
        )
        self.item_ids = tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        self.titles = tbl["item_title"].to_pylist()
        self.brands = tbl["brand_name"].to_pylist()
        self.sellers = tbl["seller_name"].to_pylist()
        self.cat1 = tbl["category_level1_name"].to_pylist()
        self.cat2 = tbl["category_level2_name"].to_pylist()
        self.cat3 = tbl["category_level3_name"].to_pylist()
        self.prices = tbl["price_median_yuan"].to_numpy(zero_copy_only=False).astype(np.float32)
        self.price_missing = tbl["price_missing"].to_numpy(zero_copy_only=False).astype(np.int8)
        self.popularity = tbl["item_popularity"].to_pylist()

        self.id_to_row: Dict[int, int] = {int(iid): i for i, iid in enumerate(self.item_ids)}
        self.item_id_map = np.load(self.indices_dir / "item_id_map.npy").astype(np.int64)
        print(f"[CatalogBackend] Metadata loaded ({len(self.item_ids):,} items) in {time.time() - t0:.1f}s", flush=True)

        self.bm25 = None
        self.faiss_index = None
        self.bge_tok = None
        self.bge_mod = None
        if load_retrievers:
            self._load_retrievers()

    def _load_retrievers(self):
        t0 = time.time()
        jieba.setLogLevel(60)
        self.bm25 = bm25s.BM25.load(str(self.indices_dir / "bm25s_items"), mmap=False, load_corpus=False)
        try:
            self.bm25.activate_numba_scorer()
        except Exception:
            pass

        rcfg = self.cfg["retrieval"]
        nlist = int(rcfg["faiss_nlist"])
        faiss_path = self.indices_dir / f"faiss_bge_ft_ivf{nlist}_flat.index"
        if not faiss_path.exists():
            faiss_path = self.indices_dir / f"faiss_bge_ivf{nlist}_flat.index"
        faiss.omp_set_num_threads(20)
        self.faiss_index = faiss.read_index(str(faiss_path))
        self.faiss_index.nprobe = int(rcfg["faiss_nprobe"])

        bge_path = self.cfg["models"]["bge_ft_model"]
        if not Path(bge_path).exists():
            bge_path = "models/bge-base-zh-v1.5"
        self.bge_tok = AutoTokenizer.from_pretrained(bge_path)
        self.bge_mod = AutoModel.from_pretrained(bge_path, torch_dtype=torch.float16).to(self.device)
        self.bge_mod.eval()
        print(f"[CatalogBackend] BM25s + Faiss ({faiss_path.name}) + BGE ready in {time.time() - t0:.1f}s", flush=True)

    def unload_bge_gpu(self):
        """Free GPU VRAM before spawning Dual-GPU LLM workers."""
        if self.bge_mod is not None:
            self.bge_mod.to("cpu")
            torch.cuda.empty_cache()

    def reload_bge_gpu(self):
        if self.bge_mod is not None:
            self.bge_mod.to(self.device)

    # ------------------------------------------------------------------
    # Tool 1: hybrid_search (batch-capable for high throughput)
    # ------------------------------------------------------------------
    def batch_hybrid_search(
        self,
        queries: List[str],
        top_k: int = 100,
    ) -> Tuple[List[List[int]], List[Dict[int, float]], float]:
        """Run BM25 + BGE-ft Faiss RRF hybrid retrieval for a batch of queries."""
        if not queries:
            return [], [], 0.0
        self.reload_bge_gpu()
        t0 = time.time()
        rcfg = self.cfg["retrieval"]
        k_ch = int(rcfg["top_k_per_channel"])
        rrf_k = int(rcfg["rrf_k"])
        w_bm25 = float(rcfg["w_bm25"])
        w_bge = float(rcfg["w_bge"])

        # 1. BM25
        q_tokens = [[w for w in jieba.cut_for_search(q or "") if w.strip()] for q in queries]
        bm25_idx, _ = self.bm25.retrieve(q_tokens, k=k_ch, n_threads=16, show_progress=False)
        bm25_ids = self.item_id_map[bm25_idx]

        # 2. BGE-ft Dense
        q_embs = []
        with torch.inference_mode():
            for s in range(0, len(queries), 512):
                enc = self.bge_tok(
                    queries[s : s + 512],
                    padding=True,
                    truncation=True,
                    max_length=48,
                    return_tensors="pt",
                ).to(self.device)
                cls = torch.nn.functional.normalize(self.bge_mod(**enc).last_hidden_state[:, 0], p=2, dim=-1)
                q_embs.append(cls.float().cpu().numpy())
        q_embs = np.ascontiguousarray(np.concatenate(q_embs, axis=0), dtype=np.float32)
        dense_scores, dense_idx = self.faiss_index.search(q_embs, k_ch)
        dense_ids = self.item_id_map[np.clip(dense_idx, 0, len(self.item_id_map) - 1)]

        # 3. RRF Fusion + retain dense cosine score as confidence proxy
        fused_ids_list: List[List[int]] = []
        dense_score_maps: List[Dict[int, float]] = []
        for b_row, d_row, d_sc in zip(bm25_ids, dense_ids, dense_scores):
            scores: Dict[int, float] = {}
            for rank, iid in enumerate(b_row):
                ii = int(iid)
                scores[ii] = scores.get(ii, 0.0) + w_bm25 / (rrf_k + rank + 1)
            dmap: Dict[int, float] = {}
            for rank, (iid, sc) in enumerate(zip(d_row, d_sc)):
                ii = int(iid)
                scores[ii] = scores.get(ii, 0.0) + w_bge / (rrf_k + rank + 1)
                dmap[ii] = float(sc)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            fused_ids_list.append([x[0] for x in ranked])
            dense_score_maps.append(dmap)

        elapsed = time.time() - t0
        self.unload_bge_gpu()
        return fused_ids_list, dense_score_maps, elapsed

    # ------------------------------------------------------------------
    # Tool 3: item_detail_lookup (batch cap = 10)
    # ------------------------------------------------------------------
    def item_detail_lookup(self, item_ids: List[int], max_items: int = 10) -> List[Dict[str, Any]]:
        out = []
        for iid in item_ids[:max_items]:
            r = self.id_to_row.get(int(iid))
            if r is None:
                continue
            p_miss = int(self.price_missing[r])
            price = None if p_miss == 1 or np.isnan(self.prices[r]) else round(float(self.prices[r]), 2)
            out.append(
                {
                    "item_id": int(iid),
                    "title": (self.titles[r] or "")[:50],
                    "brand": self.brands[r] or "UNKNOWN",
                    "seller": self.sellers[r] or "UNKNOWN",
                    "category": "/".join(x for x in (self.cat1[r], self.cat2[r], self.cat3[r]) if x and x not in STOP_PLACEHOLDERS),
                    "price_yuan": price,
                    "price_missing": p_miss,
                }
            )
        return out

    # ------------------------------------------------------------------
    # Tool 2: attribute_price_filter (Three-State: +1 / -1 / 0 UNKNOWN)
    # ------------------------------------------------------------------
    def evaluate_item_constraints(
        self,
        item_id: int,
        intent: Dict[str, Any],
        dense_conf: Optional[float] = None,
        price_relax_ratio: float = 0.0,
        ignore_brands: bool = False,
        ignore_attrs: bool = False,
    ) -> Dict[str, Any]:
        """Compute three-state constraint evidence for one (intent, item_id) pair."""
        r = self.id_to_row.get(int(item_id))
        if r is None:
            return {
                "item_id": int(item_id),
                "hard_price_state": 0,
                "hard_brand_state": 0,
                "hard_category_state": 0,
                "budget_delta": 0.0,
                "price_missing_mask": 1,
                "soft_pref_match_ratio": 0.0,
                "missing_attr_mask": 1.0,
                "agent_relevance_conf": float(np.clip(dense_conf if dense_conf is not None else 0.5, 0.0, 1.0)),
            }

        title = (self.titles[r] or "").lower()
        brand = (self.brands[r] or "").strip()
        brand_l = brand.lower()
        brand_missing = 1 if (not brand or brand in STOP_PLACEHOLDERS) else 0
        cats_str = " ".join(
            (x or "").lower() for x in (self.cat1[r], self.cat2[r], self.cat3[r]) if x and x not in STOP_PLACEHOLDERS
        )
        full_text = f"{title} {brand_l} {cats_str}"

        p_miss = int(self.price_missing[r])
        price = float(self.prices[r]) if (p_miss == 0 and not np.isnan(self.prices[r])) else None
        if price is None:
            p_miss = 1

        # 1. Three-state hard_price_state
        bmin = intent.get("budget_min")
        bmax = intent.get("budget_max")
        has_budget = (bmin is not None) or (bmax is not None)
        if not has_budget:
            hard_price_state = 0
            budget_delta = 0.0
        elif p_miss == 1:
            hard_price_state = 0  # UNKNOWN: never falsely reject!
            budget_delta = 0.0
        else:
            eff_min = (bmin * (1.0 - price_relax_ratio)) if bmin is not None else 0.0
            eff_max = (bmax * (1.0 + price_relax_ratio)) if bmax is not None else 1e9
            if eff_min <= price <= eff_max:
                hard_price_state = 1
            else:
                hard_price_state = -1
            mid = 0.5 * ((bmin or 0.0) + (bmax if bmax is not None else (bmin or price)))
            span = abs((bmax if bmax is not None else mid) - (bmin or 0.0)) + 1.0
            budget_delta = float(np.clip((price - mid) / span, -5.0, 5.0))

        # 2. Three-state hard_brand_state
        must_brands = intent.get("must_brands") or []
        if not must_brands or ignore_brands:
            hard_brand_state = 0
        else:
            hit = any(mb.lower() in brand_l or mb.lower() in title for mb in must_brands)
            if hit:
                hard_brand_state = 1
            elif brand_missing == 1:
                hard_brand_state = 0  # UNKNOWN
            else:
                hard_brand_state = -1

        # 3. Three-state hard_category_state
        target_cat = (intent.get("target_category") or "").strip().lower()
        if not target_cat:
            hard_category_state = 0
        elif not cats_str and not title:
            hard_category_state = 0
        else:
            # Match full category or >=2-char tokens from target_cat
            cat_hit = (target_cat in cats_str) or (target_cat in title)
            if not cat_hit and len(target_cat) >= 2:
                toks = [w for w in jieba.cut(target_cat) if len(w.strip()) >= 2]
                cat_hit = any(t in cats_str or t in title for t in toks)
            hard_category_state = 1 if cat_hit else -1

        # 4. Soft preferences + must_attrs coverage
        pref_terms = list(intent.get("soft_prefs") or [])
        if not ignore_attrs:
            pref_terms.extend(intent.get("must_attrs") or [])
        if pref_terms:
            hits = sum(1 for pt in pref_terms if pt.lower() in full_text)
            soft_ratio = hits / len(pref_terms)
        else:
            soft_ratio = 0.0

        missing_mask = 0.5 * (p_miss + brand_missing)
        conf = float(np.clip(dense_conf if dense_conf is not None else 0.5, 0.0, 1.0))

        return {
            "item_id": int(item_id),
            "hard_price_state": hard_price_state,
            "hard_brand_state": hard_brand_state,
            "hard_category_state": hard_category_state,
            "budget_delta": round(budget_delta, 4),
            "price_missing_mask": p_miss,
            "soft_pref_match_ratio": round(soft_ratio, 4),
            "missing_attr_mask": round(missing_mask, 4),
            "agent_relevance_conf": round(conf, 4),
        }

    def attribute_price_filter(
        self,
        candidate_ids: List[int],
        intent: Dict[str, Any],
        dense_scores: Optional[Dict[int, float]] = None,
        strict_unknown_reject: bool = False,
        price_relax_ratio: float = 0.0,
        ignore_brands: bool = False,
        ignore_attrs: bool = False,
    ) -> Tuple[List[int], Dict[int, Dict[str, Any]]]:
        """
        Filter candidates using three-state verification.
        - If strict_unknown_reject=False (Ours): reject only explicit violations (-1);
          rank (+1) satisfied above (0) UNKNOWN.
        - If strict_unknown_reject=True (B6a/B6b naive): reject both (-1) and (0 UNKNOWN)
          when a constraint is specified.
        """
        dense_scores = dense_scores or {}
        has_budget = (intent.get("budget_min") is not None) or (intent.get("budget_max") is not None)
        has_brand = bool(intent.get("must_brands")) and not ignore_brands
        has_cat = bool(intent.get("target_category"))

        kept_scored = []
        ev_map: Dict[int, Dict[str, Any]] = {}
        for rank, iid in enumerate(candidate_ids):
            ev = self.evaluate_item_constraints(
                iid,
                intent,
                dense_conf=dense_scores.get(iid),
                price_relax_ratio=price_relax_ratio,
                ignore_brands=ignore_brands,
                ignore_attrs=ignore_attrs,
            )
            ev_map[iid] = ev

            if strict_unknown_reject:
                bad_p = has_budget and (ev["hard_price_state"] != 1)
                bad_b = has_brand and (ev["hard_brand_state"] != 1)
                bad_c = has_cat and (ev["hard_category_state"] == -1)
            else:
                bad_p = ev["hard_price_state"] == -1
                bad_b = ev["hard_brand_state"] == -1
                bad_c = ev["hard_category_state"] == -1

            if bad_p or bad_b or bad_c:
                continue

            # Prioritize explicit (+1) matches > (0) UNKNOWN, breaking ties by soft ratio & original RRF rank
            sat_score = (
                2.0 * ev["hard_price_state"]
                + 1.5 * ev["hard_brand_state"]
                + 1.0 * ev["hard_category_state"]
                + 0.8 * ev["soft_pref_match_ratio"]
                - 0.015 * rank
            )
            kept_scored.append((sat_score, iid))

        kept_scored.sort(key=lambda x: x[0], reverse=True)
        return [iid for _, iid in kept_scored], ev_map

    # ------------------------------------------------------------------
    # Tool 4: relax_and_fallback (3-Level Relaxation + Tier 1 Fallback)
    # ------------------------------------------------------------------
    def relax_and_fallback(
        self,
        raw_candidates: List[int],
        intent: Dict[str, Any],
        dense_scores: Optional[Dict[int, float]] = None,
        min_keep: int = 5,
        target_k: int = 50,
        price_relax_ratio: float = 0.15,
    ) -> Tuple[List[int], int, Dict[int, Dict[str, Any]]]:
        """
        Execute 3-level priority relaxation when strict three-state filtering yields < min_keep:
          Level 0: Three-state strict (no -1 violations, UNKNOWN kept)
          Level 1: Relax soft_prefs / must_attrs
          Level 2: Relax price budget by +/- price_relax_ratio (15%)
          Level 3: Relax brand constraint, keep core category
          Level 4: Fallback to raw hybrid_search top-K (parse_ok=0 or still < min_keep)
        """
        # Level 0
        kept, ev_map = self.attribute_price_filter(
            raw_candidates, intent, dense_scores=dense_scores, strict_unknown_reject=False
        )
        if len(kept) >= min_keep:
            # Pad up to target_k using remaining non-violating or raw order if needed
            return self._pad_to_k(kept, raw_candidates, target_k), 0, ev_map

        # Level 1: ignore must_attrs
        kept1, ev1 = self.attribute_price_filter(
            raw_candidates, intent, dense_scores=dense_scores, strict_unknown_reject=False, ignore_attrs=True
        )
        if len(kept1) >= min_keep:
            return self._pad_to_k(kept1, raw_candidates, target_k), 1, ev1

        # Level 2: relax price +-15%
        kept2, ev2 = self.attribute_price_filter(
            raw_candidates,
            intent,
            dense_scores=dense_scores,
            strict_unknown_reject=False,
            price_relax_ratio=price_relax_ratio,
            ignore_attrs=True,
        )
        if len(kept2) >= min_keep:
            return self._pad_to_k(kept2, raw_candidates, target_k), 2, ev2

        # Level 3: relax brand too
        kept3, ev3 = self.attribute_price_filter(
            raw_candidates,
            intent,
            dense_scores=dense_scores,
            strict_unknown_reject=False,
            price_relax_ratio=price_relax_ratio,
            ignore_brands=True,
            ignore_attrs=True,
        )
        if len(kept3) >= min_keep:
            return self._pad_to_k(kept3, raw_candidates, target_k), 3, ev3

        # Level 4: Tier 1 RRF fallback
        return raw_candidates[:target_k], 4, ev_map

    @staticmethod
    def _pad_to_k(kept: List[int], raw_candidates: List[int], target_k: int) -> List[int]:
        if len(kept) >= target_k:
            return kept[:target_k]
        seen = set(kept)
        out = list(kept)
        for iid in raw_candidates:
            if iid not in seen:
                out.append(iid)
                seen.add(iid)
                if len(out) >= target_k:
                    break
        return out

    def compute_three_state_csr(
        self,
        pred_ids_list: List[List[int]],
        intents: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> Dict[str, float]:
        """Compute Three-State Constraint Satisfaction Rate (CSR) & non-violation rate on top-K."""
        strict_sat, non_viol, checked_sessions = [], [], 0
        for preds, intent in zip(pred_ids_list, intents):
            has_c = (
                intent.get("budget_min") is not None
                or intent.get("budget_max") is not None
                or bool(intent.get("must_brands"))
                or bool(intent.get("target_category"))
            )
            if not has_c:
                continue
            checked_sessions += 1
            cands = preds[:top_k]
            if not cands:
                strict_sat.append(0.0)
                non_viol.append(0.0)
                continue
            n_sat, n_nv = 0, 0
            for iid in cands:
                ev = self.evaluate_item_constraints(iid, intent)
                states = []
                if intent.get("budget_min") is not None or intent.get("budget_max") is not None:
                    states.append(ev["hard_price_state"])
                if intent.get("must_brands"):
                    states.append(ev["hard_brand_state"])
                if intent.get("target_category"):
                    states.append(ev["hard_category_state"])
                if all(s == 1 for s in states):
                    n_sat += 1
                if all(s != -1 for s in states):
                    n_nv += 1
            strict_sat.append(n_sat / len(cands))
            non_viol.append(n_nv / len(cands))
        return {
            "constrained_sessions": checked_sessions,
            f"CSR_strict@{top_k}": float(np.mean(strict_sat)) if strict_sat else 0.0,
            f"CSR_non_violation@{top_k}": float(np.mean(non_viol)) if non_viol else 0.0,
        }
