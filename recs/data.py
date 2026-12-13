"""Loading MovieLens 1M and the temporal leave-last-N-out split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .fetch import fetch

POSITIVE_RATING = 4  # rating >= 4 counts as a positive (implicit feedback)


def load_raw(path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ratings, movies). Ratings are in file order, which is the tie-break for equal timestamps."""
    path = path or fetch()
    ratings = pd.read_csv(path / "ratings.dat", sep="::", engine="python", names=["user", "item", "rating", "ts"])
    movies = pd.read_csv(
        path / "movies.dat", sep="::", engine="python", names=["item", "title", "genres"], encoding="latin-1"
    )
    ratings["order"] = np.arange(len(ratings))
    return ratings, movies


def reindex(ratings: pd.DataFrame, movies: pd.DataFrame):
    """Map raw ids to 0..n-1. The catalogue is every movie that has at least one rating."""
    users = np.sort(ratings["user"].unique())
    items = np.sort(ratings["item"].unique())
    umap = {u: i for i, u in enumerate(users)}
    imap = {m: i for i, m in enumerate(items)}
    r = ratings.copy()
    r["u"] = r["user"].map(umap).astype(np.int32)
    r["i"] = r["item"].map(imap).astype(np.int32)
    r["pos"] = r["rating"] >= POSITIVE_RATING
    m = movies[movies["item"].isin(imap)].copy()
    m["i"] = m["item"].map(imap).astype(np.int32)
    m = m.sort_values("i").reset_index(drop=True)
    return r, m, len(users), len(items)


@dataclass
class Holdout:
    history: pd.DataFrame  # all ratings (any score) that happened before each user's cut
    heldout: pd.DataFrame  # the held-out positives (at most n per user)
    eval_users: np.ndarray  # users that have a held-out set


def temporal_holdout(df: pd.DataFrame, n_hold: int, min_keep: int) -> Holdout:
    """Per user, hold out the last `n_hold` positives in time.

    A user is only split if they keep at least `min_keep` positives in history.
    The cut is placed at the first held-out positive: everything before it (any
    rating) is history, everything from it onwards is dropped from this stage.
    Order is (timestamp, file order).
    """
    df = df.sort_values(["u", "ts", "order"], kind="stable").reset_index(drop=True)
    seq = df.groupby("u").cumcount().to_numpy()
    pos = df["pos"].to_numpy()
    # rank of each positive counted from the end of the user's positives (1 = last positive)
    pos_cum = df.assign(p=pos.astype(int)).groupby("u")["p"].cumsum().to_numpy()
    pos_tot = df.assign(p=pos.astype(int)).groupby("u")["p"].transform("sum").to_numpy()
    from_end = pos_tot - pos_cum + 1  # 1 for the last positive
    splittable = pos_tot >= n_hold + min_keep
    is_held = pos & (from_end <= n_hold) & splittable
    # cut position (sequence index of the earliest held-out positive) per user
    cut = pd.Series(np.where(is_held, seq, np.iinfo(np.int64).max)).groupby(df["u"].to_numpy()).transform("min").to_numpy()
    history_mask = seq < cut
    heldout = df[is_held]
    return Holdout(df[history_mask], heldout, np.sort(heldout["u"].unique()))


def to_csr(df: pd.DataFrame, n_users: int, n_items: int, positives_only: bool = True) -> sp.csr_matrix:
    d = df[df["pos"]] if positives_only else df
    m = sp.csr_matrix(
        (np.ones(len(d), dtype=np.float32), (d["u"].to_numpy(), d["i"].to_numpy())), shape=(n_users, n_items)
    )
    m.data[:] = 1.0
    return m


def genre_matrix(movies: pd.DataFrame, n_items: int) -> tuple[sp.csr_matrix, list[str]]:
    genres = sorted({g for gs in movies["genres"] for g in gs.split("|")})
    gi = {g: k for k, g in enumerate(genres)}
    rows, cols = [], []
    for i, gs in zip(movies["i"], movies["genres"]):
        for g in gs.split("|"):
            rows.append(i)
            cols.append(gi[g])
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, len(genres))), genres


@dataclass
class Split:
    n_users: int
    n_items: int
    # test stage
    train_full_pos: sp.csr_matrix  # positives in history before the test cut
    seen_full: sp.csr_matrix  # every rated item in that history (never re-recommended)
    test: sp.csr_matrix
    # validation stage (carved from train_full only)
    train_dev_pos: sp.csr_matrix
    seen_dev: sp.csr_matrix
    val: sp.csr_matrix
    train_full_df: pd.DataFrame
    test_users: np.ndarray
    val_users: np.ndarray
    item_genres: sp.csr_matrix
    genres: list[str]
    movies: pd.DataFrame


def make_split(n_hold: int = 5, min_keep: int = 3, path: Path | None = None) -> Split:
    ratings, movies = load_raw(path)
    r, m, nu, ni = reindex(ratings, movies)
    outer = temporal_holdout(r, n_hold, min_keep)
    inner = temporal_holdout(outer.history, n_hold, min_keep)
    g, genres = genre_matrix(m, ni)
    return Split(
        n_users=nu,
        n_items=ni,
        train_full_pos=to_csr(outer.history, nu, ni),
        seen_full=to_csr(outer.history, nu, ni, positives_only=False),
        test=to_csr(outer.heldout.assign(pos=True), nu, ni),
        train_dev_pos=to_csr(inner.history, nu, ni),
        seen_dev=to_csr(inner.history, nu, ni, positives_only=False),
        val=to_csr(inner.heldout.assign(pos=True), nu, ni),
        train_full_df=outer.history,
        test_users=outer.eval_users,
        val_users=inner.eval_users,
        item_genres=g,
        genres=genres,
        movies=m,
    )
