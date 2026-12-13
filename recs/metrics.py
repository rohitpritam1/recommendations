"""Ranking metrics. All are computed against the full catalogue (no sampled negatives)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def hit_matrix(recs: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """hits[u, j] = 1 when the item at rank j for user u is relevant. `relevant` has one row per user in recs."""
    rel = relevant.toarray() > 0
    return np.take_along_axis(rel, recs, axis=1).astype(np.float64)


def per_user_metrics(recs: np.ndarray, relevant: sp.csr_matrix, k: int = 10) -> dict[str, np.ndarray]:
    """Recall@k, NDCG@k and MAP@k (AP@k) for each user. Binary relevance."""
    recs = recs[:, :k]
    hits = hit_matrix(recs, relevant)
    n_rel = np.asarray(relevant.sum(axis=1)).ravel()
    ranks = np.arange(1, recs.shape[1] + 1)
    discount = 1.0 / np.log2(ranks + 1)
    dcg = (hits * discount).sum(axis=1)
    ideal_len = np.minimum(n_rel, recs.shape[1]).astype(int)
    cum_discount = np.concatenate([[0.0], np.cumsum(discount)])
    idcg = cum_discount[ideal_len]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndcg = np.where(idcg > 0, dcg / idcg, 0.0)
        recall = np.where(n_rel > 0, hits.sum(axis=1) / n_rel, 0.0)
        precision_at = np.cumsum(hits, axis=1) / ranks
        ap = np.where(ideal_len > 0, (precision_at * hits).sum(axis=1) / np.maximum(ideal_len, 1), 0.0)
    return {"recall": recall, "ndcg": ndcg, "map": ap}


def catalogue_coverage(recs: np.ndarray, n_items: int) -> float:
    """Share of the catalogue that appears in at least one recommendation list."""
    return float(np.unique(recs).size / n_items)


def popularity_percentile(counts: np.ndarray) -> np.ndarray:
    """Percentile in (0, 1] of each item by popularity. 1.0 is the most popular item. Ties share the average rank."""
    from scipy.stats import rankdata

    return rankdata(counts, method="average") / len(counts)


def mean_popularity_percentile(recs: np.ndarray, pct: np.ndarray) -> float:
    return float(pct[recs].mean())


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval for the mean, resampling users."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean difference a - b with a 95% bootstrap interval (same users resampled for both)."""
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return float(d.mean()), lo, hi
