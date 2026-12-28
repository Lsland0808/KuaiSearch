"""Unit tests for Track 1 & Track 2 aligned evaluation and leaderboard logic."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "p3/ranking"))
sys.path.insert(0, str(ROOT / "p3/eval"))

from align_baselines_train import encode_hist_click_sequences
from align_ranking_leaderboard import (
    render_ranking_markdown,
    run_aligned_evaluation,
    validate_prediction_vector,
)
from align_recall_leaderboard import (
    per_session_recall_hr,
    render_recall_markdown,
    session_paired_bootstrap,
    summarize_predictions,
)
from eval_router_recall import compute_routed_cost, mix_routed_candidates
from benchmark_router_latency import stratified_sample_indices, summarize_latency_distribution


def _make_synthetic_rank_df(n_sessions: int = 20, items_per_sess: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for s in range(n_sessions):
        for j in range(items_per_sess):
            rows.append(
                {
                    "user_id": s + 1,
                    "session_id": s + 1,
                    "target_item_id": s * 100 + j + 1,
                    "is_clicked": int(j in (0, 1)),
                    "is_purchased": int(j == 0 and s % 3 == 0),
                    "b": 1.0 if j < 4 else np.nan,
                    "o": 1.0 if j >= 1 else np.nan,
                    "jaccard": 0.5 if s % 2 == 0 else np.nan,
                    "query_complexity": "complex_multi_constraint" if s % 2 == 0 else "simple_short",
                    "item_popularity": "head" if j < 3 else "tail",
                    "price_completeness": "has_price" if j % 2 == 0 else "price_unknown",
                    "user_activity": "active",
                }
            )
    df = pd.DataFrame(rows)
    assert len(df) == n_sessions * items_per_sess
    return df


def test_validate_prediction_vector_rejects_bad_inputs():
    ok = validate_prediction_vector(np.array([0.0, 0.5, 1.0]), 3, "ok")
    assert ok.shape == (3,)

    with pytest.raises(ValueError, match="length mismatch"):
        validate_prediction_vector(np.array([0.2, 0.8]), 3, "len")
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_prediction_vector(np.array([0.2, np.nan, 0.8]), 3, "nan")
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        validate_prediction_vector(np.array([-0.1, 0.5, 0.8]), 3, "neg")
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        validate_prediction_vector(np.array([0.1, 0.5, 1.2]), 3, "gt1")


def test_encode_hist_click_sequences_alignment_and_oov():
    vocab = pd.Index([10, 20, 30, 40], dtype=np.int64)
    seqs = [
        None,
        [],
        [10, 999, 30],
        [1, 2, 10, 20, 30, 40],  # should right-truncate to last 4
    ]
    enc = encode_hist_click_sequences(seqs, vocab, seq_len=4)
    assert enc.shape == (4, 4)
    np.testing.assert_array_equal(enc[0], [0, 0, 0, 0])
    np.testing.assert_array_equal(enc[1], [0, 0, 0, 0])
    np.testing.assert_array_equal(enc[2], [1, 0, 3, 0])
    np.testing.assert_array_equal(enc[3], [1, 2, 3, 4])


def test_run_aligned_evaluation_and_holm_monotonicity():
    r = _make_synthetic_rank_df()
    rng = np.random.default_rng(123)
    y = r["is_clicked"].to_numpy(dtype=np.float64)
    strong = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.08, len(y)), 1e-4, 1 - 1e-4)
    weak = np.clip(0.45 + 0.1 * y + rng.normal(0, 0.15, len(y)), 1e-4, 1 - 1e-4)
    rand = np.clip(rng.uniform(0.1, 0.9, len(y)), 1e-4, 1 - 1e-4)

    model_preds = {
        "Ours_PLE_R3_BCE_D7": [("42", strong, strong), ("2026", np.clip(strong + 0.01, 0, 1), strong)],
        "B10_PLE_base_D6": [("42", weak, weak), ("2026", np.clip(weak + 0.01, 0, 1), weak)],
        "B7_LLM_Listwise": [("single", rand, rand)],
    }
    payload, bs, slices_df = run_aligned_evaluation(
        r=r,
        model_preds=model_preds,
        reps=200,
        enforce_counts=False,
        enforce_regression=False,
    )
    assert "union" in payload["leaderboard"]
    assert "exposure" in payload["leaderboard"]
    assert payload["leaderboard"]["union"][0]["model"] == "Ours_PLE_R3_BCE_D7"
    assert not slices_df.empty

    union_bs = bs["union"]
    # Verify Holm-adjusted p-values are bounded in [0, 1] and >= raw p
    for k, v in union_bs.items():
        assert 0.0 <= v["p"] <= 1.0
        assert v["p"] <= v["holm"] <= 1.0
    sorted_by_p = sorted(union_bs.values(), key=lambda x: x["p"])
    for a, b in zip(sorted_by_p, sorted_by_p[1:]):
        assert a["holm"] <= b["holm"] + 1e-12

    md = render_ranking_markdown(payload, bs)
    assert "Ours_PLE_R3_BCE_D7" in md
    assert "B7_LLM_Listwise" in md


def test_run_aligned_evaluation_enforces_pool_counts():
    r = _make_synthetic_rank_df()
    p = np.full(len(r), 0.5)
    with pytest.raises(ValueError, match="Pool exposure mismatch"):
        run_aligned_evaluation(
            r=r,
            model_preds={"B10_PLE_base_D6": [("42", p, p)]},
            reps=50,
            enforce_counts=True,
            enforce_regression=False,
        )


def test_recall_metrics_bootstrap_and_markdown():
    preds = [[1, 2, 3], [4, 5, 6], [7, 8], []]
    pos = [{1, 9}, {5}, set(), {10}]
    comp = ["complex_multi_constraint", "simple_short", "simple_short", "complex_multi_constraint"]
    sm, ps = summarize_predictions(preds, pos, comp)
    assert sm["n_total"] == 4
    assert sm["n_pos_sessions"] == 3
    assert pytest.approx(sm["empty_candidate_rate"]) == 0.25
    assert pytest.approx(sm["Recall@50"]) == (0.5 + 1.0 + 0.0) / 3.0

    # Paired bootstrap
    ours_r = np.array([0.5, 1.0, 0.8, 0.6, 0.7])
    base_r = np.array([0.2, 0.5, 0.4, 0.3, 0.2])
    bs = session_paired_bootstrap(ours_r, {"B1": base_r, "B2": ours_r}, reps=200)
    assert bs["B1"]["delta"] > 0
    assert bs["B2"]["delta"] == 0.0
    assert bs["B1"]["p"] <= bs["B1"]["holm"] <= 1.0

    md = render_recall_markdown(
        native_table={"Ours": sm, "B1": sm},
        bootstrap_r50={"B1": bs["B1"]},
        bootstrap_hr50={"B1": bs["B1"]},
        bootstrap_complex_r50={"B1": bs["B1"]},
        stress_table={},
        b3_footnote={"Recall@10": 0.1251, "Recall@50": 0.2656, "HR@50": 0.3645},
    )
    assert "1,203,690" in md
    assert "B3 LC-Rec" in md


def test_router_mix_and_cost_accounting():
    ours = [[10, 11], [20, 21], [30, 31], [40, 41]]
    fast = [[1, 2], [3, 4], [5, 6], [7, 8]]
    probs = np.array([0.1, 0.79, 0.80, 0.95])
    toks = np.array([500.0, 600.0, 700.0, 800.0])

    m0, u0 = mix_routed_candidates(ours, fast, probs, tau=0.0, top_k=2)
    assert m0 == ours and u0.all()

    m1, u1 = mix_routed_candidates(ours, fast, probs, tau=1.0, top_k=2)
    assert m1 == fast and not u1.any()

    m08, u08 = mix_routed_candidates(ours, fast, probs, tau=0.8, top_k=2)
    assert u08.tolist() == [False, False, True, True]
    assert m08 == [[1, 2], [3, 4], [30, 31], [40, 41]]

    cost = compute_routed_cost(u08, toks, router_ms=0.01, fast_ms=15.0, slow_ms=369.79, full_slow_tokens_mean=650.0)
    assert pytest.approx(cost["slow_path_ratio"]) == 0.5
    assert pytest.approx(cost["avg_tokens"]) == (700.0 + 800.0) / 4.0
    assert cost["latency_saving_pct"] > 40.0
    assert cost["token_saving_pct"] > 40.0


def test_latency_distribution_and_stratified_sample():
    st = summarize_latency_distribution([10.0, 20.0, 30.0, 40.0, 100.0])
    assert st["n"] == 5
    assert pytest.approx(st["mean"]) == 40.0
    assert pytest.approx(st["p50"]) == 30.0
    assert st["p95"] >= st["p90"] >= st["p50"]
    assert st["min"] == 10.0 and st["max"] == 100.0

    is_slow = np.array([True] * 314 + [False] * 686)
    idx = stratified_sample_indices(is_slow, n_sample=200, seed=42)
    assert len(idx) == 200
    assert len(set(idx.tolist())) == 200
    assert int(is_slow[idx].sum()) == 63
