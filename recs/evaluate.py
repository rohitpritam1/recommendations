"""Score users in batches against the full catalogue and collect every metric."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .metrics import catalogue_coverage, mean_popularity_percentile, per_user_metrics, topk_indices

K = 10


@dataclass
class EvalResult:
    users: np.ndarray
    per_user: dict[str, np.ndarray]
    recs: np.ndarray
    coverage: float
    pop_pct: float

    def summary(self) -> dict[str, float]:
        return {
            "recall@10": float(self.per_user["recall"].mean()),
            "ndcg@10": float(self.per_user["ndcg"].mean()),
            "map@10": float(self.per_user["map"].mean()),
            "coverage": self.coverage,
            "pop_percentile": self.pop_pct,
        }


def evaluate(score_fn, users: np.ndarray, hist: sp.csr_matrix, seen: sp.csr_matrix, rel: sp.csr_matrix,
             pop_pct: np.ndarray, batch: int = 1000) -> EvalResult:
    """score_fn(history_rows, seen_rows) -> dense scores. `hist` and `seen` are indexed by user id.
    Items in `seen` are removed from the ranking. Everything else in the catalogue is ranked."""
    recs, parts = [], {"recall": [], "ndcg": [], "map": []}
    n_items = hist.shape[1]
    for s in range(0, len(users), batch):
        u = users[s : s + batch]
        sc = score_fn(hist[u], seen[u]).astype(np.float32, copy=True)
        sc[seen[u].toarray() > 0] = -np.inf
        top = topk_indices(sc, K)
        recs.append(top)
        m = per_user_metrics(top, rel[u], K)
        for key in parts:
            parts[key].append(m[key])
    recs = np.vstack(recs)
    return EvalResult(users, {k: np.concatenate(v) for k, v in parts.items()}, recs,
                      catalogue_coverage(recs, n_items), mean_popularity_percentile(recs, pop_pct))
