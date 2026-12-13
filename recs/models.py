"""Baselines and models. Each model is fitted on a binary user-item matrix and scores
dense (users x items) arrays from a user's history rows, so the same code serves
trained users and brand-new users."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Popular:
    name = "Most popular"

    def fit(self, X: sp.csr_matrix):
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def scores(self, hist: sp.csr_matrix) -> np.ndarray:
        return np.tile(self.pop, (hist.shape[0], 1))


class GenrePopular:
    """Items from the user's top-G genres first (by popularity), then everything else by popularity."""

    name = "Popular in top genres"

    def __init__(self, item_genres: sp.csr_matrix, top_g: int = 2):
        self.G = item_genres
        self.top_g = top_g

    def fit(self, X: sp.csr_matrix):
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def scores(self, hist: sp.csr_matrix) -> np.ndarray:
        profile = (hist @ self.G).toarray()  # users x genres
        top = np.argpartition(-profile, self.top_g - 1, axis=1)[:, : self.top_g]
        mask_g = np.zeros_like(profile)
        np.put_along_axis(mask_g, top, 1.0, axis=1)
        mask_g[profile.sum(axis=1) == 0] = 0.0  # no history: plain popularity
        in_top = (mask_g @ self.G.T.toarray()) > 0
        return self.pop[None, :] + in_top.astype(np.float32) * (self.pop.max() + 1.0)


class ItemKNN:
    """Item-item neighbourhood model with cosine similarity, keeping the k nearest neighbours of each item."""

    name = "Item-item kNN (cosine)"

    def __init__(self, k: int = 100):
        self.k = k

    def fit(self, X: sp.csr_matrix):
        G = (X.T @ X).toarray().astype(np.float32)
        d = np.sqrt(np.maximum(np.diag(G), 1e-9))
        sim = G / d[:, None] / d[None, :]
        np.fill_diagonal(sim, 0.0)
        k = min(self.k, sim.shape[1] - 1)
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        keep = np.zeros_like(sim)
        np.put_along_axis(keep, idx, np.take_along_axis(sim, idx, axis=1), axis=1)
        self.S = sp.csr_matrix(keep.T)  # S[j, i]: similarity of history item j to candidate i (i's neighbour list)
        return self

    def scores(self, hist: sp.csr_matrix) -> np.ndarray:
        return np.asarray((hist @ self.S).todense(), dtype=np.float32)


class EASE:
    """EASE^R (Steck 2019): a closed-form linear autoencoder with a zero diagonal."""

    name = "EASE^R"

    def __init__(self, lam: float = 300.0):
        self.lam = lam

    def fit(self, X: sp.csr_matrix):
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype(np.float32)
        return self

    def scores(self, hist: sp.csr_matrix) -> np.ndarray:
        return np.asarray(hist @ self.B, dtype=np.float32)


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren, Volinsky 2008) from the `implicit` package.
    Users are scored by solving for their factors from their history, so new users work the same way."""

    name = "Implicit ALS"

    def __init__(self, factors: int = 64, regularization: float = 0.1, alpha: float = 10.0, iterations: int = 15, seed: int = 0):
        self.params = dict(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations)
        self.seed = seed

    def fit(self, X: sp.csr_matrix):
        from implicit.cpu.als import AlternatingLeastSquares

        self.model = AlternatingLeastSquares(**self.params, random_state=self.seed, num_threads=1)
        self.model.fit(X.astype(np.float32), show_progress=False)
        return self

    def scores(self, hist: sp.csr_matrix) -> np.ndarray:
        uf = self.model.recalculate_user(np.arange(hist.shape[0]), hist.astype(np.float32))
        return np.asarray(uf @ self.model.item_factors.T, dtype=np.float32)


def popularity_penalty(scores: np.ndarray, seen: sp.csr_matrix, log_pop_z: np.ndarray, beta: float) -> np.ndarray:
    """Standardise each user's scores over unseen items, then subtract beta times the item's standardised log popularity."""
    if beta == 0:
        return scores
    unseen = np.asarray(seen.todense()) == 0
    cnt = unseen.sum(axis=1, keepdims=True)
    mean = (scores * unseen).sum(axis=1, keepdims=True) / cnt
    var = (((scores - mean) ** 2) * unseen).sum(axis=1, keepdims=True) / cnt
    z = (scores - mean) / np.sqrt(var + 1e-12)
    return z - beta * log_pop_z[None, :]
