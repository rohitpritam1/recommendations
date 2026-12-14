import numpy as np
import scipy.sparse as sp

from recs.data import temporal_holdout
from recs.evaluate import evaluate
from recs.metrics import popularity_percentile
from recs.models import EASE, GenrePopular, ItemKNN, Popular, popularity_penalty


def toy():
    # 6 users x 5 items. Items 0 and 1 always go together, items 2 and 3 always go together, item 4 is rare.
    rows = [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [1, 0, 0, 0, 0]]
    return sp.csr_matrix(np.array(rows, dtype=np.float32))


def test_ease_has_zero_diagonal_and_finds_the_pair():
    X = toy()
    m = EASE(lam=1.0).fit(X)
    assert np.allclose(np.diag(m.B), 0.0)
    s = m.scores(X[5])  # user 5 only has item 0, so item 1 should score highest among the rest
    assert int(np.argmax(s[0, 1:])) + 1 == 1


def test_knn_scores_neighbours_of_history():
    X = toy()
    m = ItemKNN(k=2).fit(X)
    s = m.scores(X[5])[0]
    assert s[1] > s[2] and s[1] > s[3]


def test_popular_ranks_by_count():
    m = Popular().fit(toy())
    s = m.scores(toy()[:1])[0]
    assert np.argmax(s) in (0, 1) and s[4] == s.min()


def test_genre_popular_puts_top_genre_first():
    X = toy()
    genres = sp.csr_matrix(np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float32))
    m = GenrePopular(genres, top_g=1).fit(X)
    s = m.scores(X[3])[0]  # user 3 watched genre-1 items only
    assert min(s[2:]) > max(s[:2])


def test_popularity_penalty_beta_zero_is_identity():
    sc = np.random.default_rng(0).normal(size=(3, 5)).astype(np.float32)
    seen = sp.csr_matrix(np.zeros((3, 5), dtype=np.float32))
    assert popularity_penalty(sc, seen, np.zeros(5, dtype=np.float32), 0.0) is sc


def test_popularity_penalty_moves_ranking_away_from_popular_items():
    sc = np.array([[1.0, 1.1, 0.0, 0.0]], dtype=np.float32)  # item 1 narrowly leads
    seen = sp.csr_matrix(np.zeros((1, 4), dtype=np.float32))
    log_pop_z = np.array([0.0, 2.0, -1.0, -1.0], dtype=np.float32)  # item 1 is the popular one
    out = popularity_penalty(sc, seen, log_pop_z, 1.0)
    assert np.argmax(out[0]) == 0


def test_evaluate_never_recommends_seen_items():
    n_items = 14  # evaluation uses the top 10, so the catalogue must be larger than 10
    rng = np.random.default_rng(0)
    X = sp.csr_matrix((rng.random((6, n_items)) < 0.3).astype(np.float32))
    rel = sp.csr_matrix(np.zeros((6, n_items), dtype=np.float32))
    pct = popularity_percentile(np.asarray(X.sum(axis=0)).ravel())
    # a scorer that loves the seen items most
    fn = lambda h, s: np.asarray(h.todense()) * 10 + np.arange(n_items)[None, :] * 0.01
    res = evaluate(fn, np.arange(6), X, X, rel, pct)
    dense_seen = np.asarray(X.todense()) > 0
    for u, top in enumerate(res.recs):
        n_unseen = int((~dense_seen[u]).sum())
        assert not dense_seen[u, top[: min(10, n_unseen)]].any()


def test_holdout_with_tied_timestamps_uses_file_order():
    import pandas as pd

    rows = [{"u": 0, "i": i, "ts": 100, "order": i, "pos": True, "rating": 5} for i in range(10)]
    ho = temporal_holdout(pd.DataFrame(rows), n_hold=3, min_keep=2)
    assert sorted(ho.heldout["i"]) == [7, 8, 9]
    assert sorted(ho.history["i"]) == list(range(7))
