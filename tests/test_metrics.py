import math

import numpy as np
import scipy.sparse as sp

from recs.abtest import duration_weeks, sample_size_per_arm
from recs.data import temporal_holdout
from recs.metrics import (catalogue_coverage, mean_popularity_percentile, paired_bootstrap_diff,
                          per_user_metrics, popularity_percentile, topk_indices)


def rel(rows, n_items=10):
    m = np.zeros((len(rows), n_items))
    for u, items in enumerate(rows):
        m[u, list(items)] = 1
    return sp.csr_matrix(m)


def test_perfect_ranking():
    m = per_user_metrics(np.array([[3, 5, 7, 0, 1]]), rel([{3, 5, 7}]), k=5)
    assert m["recall"][0] == 1 and math.isclose(m["ndcg"][0], 1.0) and math.isclose(m["map"][0], 1.0)


def test_no_hits():
    m = per_user_metrics(np.array([[0, 1, 2]]), rel([{9}]), k=3)
    assert m["recall"][0] == 0 and m["ndcg"][0] == 0 and m["map"][0] == 0


def test_single_hit_at_rank_two():
    # one relevant item at rank 2 of 3
    m = per_user_metrics(np.array([[0, 4, 2]]), rel([{4}]), k=3)
    assert m["recall"][0] == 1
    assert math.isclose(m["ndcg"][0], 1 / math.log2(3))
    assert math.isclose(m["map"][0], 0.5)


def test_two_hits_known_values():
    # relevant {1, 2}; list [1, 9, 2]: hits at ranks 1 and 3
    m = per_user_metrics(np.array([[1, 9, 2]]), rel([{1, 2}]), k=3)
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3)
    assert math.isclose(m["ndcg"][0], dcg / idcg)
    assert math.isclose(m["map"][0], (1 / 1 + 2 / 3) / 2)
    assert m["recall"][0] == 1


def test_recall_partial_and_cutoff():
    # 4 relevant, only 1 found in top 2 -> recall 0.25. AP denominator is min(4, k=2)=2
    m = per_user_metrics(np.array([[0, 1]]), rel([{1, 5, 6, 7}]), k=2)
    assert math.isclose(m["recall"][0], 0.25)
    assert math.isclose(m["map"][0], 0.5 / 2)
    assert math.isclose(m["ndcg"][0], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))


def test_topk_order():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert topk_indices(s, 3).tolist() == [[1, 3, 2]]


def test_coverage():
    recs = np.array([[0, 1], [1, 2]])
    assert math.isclose(catalogue_coverage(recs, 6), 3 / 6)


def test_popularity_percentile():
    pct = popularity_percentile(np.array([10, 1, 5, 5]))
    assert pct[0] == 1.0 and math.isclose(pct[1], 0.25) and math.isclose(pct[2], 0.625)
    assert math.isclose(mean_popularity_percentile(np.array([[0, 1]]), pct), (1.0 + 0.25) / 2)


def test_paired_bootstrap_sign():
    a, b = np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0])
    d, lo, hi = paired_bootstrap_diff(a, b, n_boot=50)
    assert d == 1.0 and lo == 1.0 and hi == 1.0


def test_temporal_holdout_has_no_leakage():
    import pandas as pd

    rows = []
    for u in range(3):
        for t in range(12):
            rows.append({"u": u, "i": t, "ts": 100 + t, "order": len(rows), "pos": t % 4 != 0, "rating": 5 if t % 4 else 1})
    df = pd.DataFrame(rows)
    ho = temporal_holdout(df, n_hold=3, min_keep=2)
    assert set(ho.eval_users) == {0, 1, 2}
    for u in ho.eval_users:
        h, t = ho.history[ho.history["u"] == u], ho.heldout[ho.heldout["u"] == u]
        assert len(t) == 3 and t["pos"].all()
        assert h["ts"].max() < t["ts"].min()
        assert set(h["i"]).isdisjoint(set(t["i"]))
    # a user with too few positives is not split
    few = df[df["u"] == 0].head(4)
    assert len(temporal_holdout(few, n_hold=3, min_keep=2).eval_users) == 0


def test_sample_size_known_value():
    # classic check: 0.30 -> 0.33 at alpha 0.05, power 0.8 needs about 3,760 per arm
    assert 3700 < sample_size_per_arm(0.30, 0.10) < 3800
    assert sample_size_per_arm(0.30, 0.02) > sample_size_per_arm(0.30, 0.05)
    assert duration_weeks(1000, 30000) == 2  # never below the minimum
    assert duration_weeks(70000, 30000) == 4  # 3 weeks of enrolment + 1 follow-up
