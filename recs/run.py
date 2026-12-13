"""One command for the whole study: python -m recs.run"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import abtest
from .data import make_split
from .evaluate import evaluate
from .metrics import bootstrap_ci, paired_bootstrap_diff, popularity_percentile
from .models import ALS, EASE, GenrePopular, ItemKNN, Popular, popularity_penalty

ROOT = Path(__file__).resolve().parent.parent
BETAS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2]
BUCKETS = [(0, 20, "<20"), (20, 50, "20-49"), (50, 100, "50-99"), (100, 200, "100-199"), (200, 10**9, "200+")]
GRIDS = {
    "knn": [dict(k=k) for k in (20, 50, 100, 200, 400)],
    "ease": [dict(lam=l) for l in (50, 100, 300, 1000, 3000)],
    "als": [dict(factors=f, regularization=r, alpha=a) for f, r, a in itertools.product((16, 32, 64, 128), (0.1, 1.0, 3.0, 10.0, 30.0), (1, 2, 5, 10, 40))],
    "genre": [dict(top_g=g) for g in (1, 2, 3)],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(kind: str, params: dict, split, seed: int = 0):
    if kind == "knn":
        return ItemKNN(**params)
    if kind == "ease":
        return EASE(**params)
    if kind == "als":
        return ALS(**params, seed=seed)
    if kind == "genre":
        return GenrePopular(split.item_genres, **params)
    if kind == "pop":
        return Popular()
    raise ValueError(kind)


def run_eval(model, X, users, hist, seen, rel, beta: float = 0.0, log_pop_z=None):
    pct = popularity_percentile(np.asarray(X.sum(axis=0)).ravel())

    def fn(h, s):
        sc = model.scores(h)
        return popularity_penalty(sc, s, log_pop_z, beta) if beta else sc

    return evaluate(fn, users, hist, seen, rel, pct)


def main() -> Path:
    t0 = time.time()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / f"run_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    protocol_hash = hashlib.sha256((ROOT / "eval" / "PROTOCOL.md").read_bytes()).hexdigest()
    log("building split")
    s = make_split()
    n_items = s.n_items
    summary = {"run": stamp, "protocol_sha256": protocol_hash, "n_users": s.n_users, "n_items": n_items,
               "n_test_users": int(len(s.test_users)), "n_val_users": int(len(s.val_users)),
               "n_train_positives_full": int(s.train_full_pos.nnz), "n_test_positives": int(s.test.nnz),
               "n_train_positives_dev": int(s.train_dev_pos.nnz), "n_val_positives": int(s.val.nnz)}

    # ---------------- tuning on validation (carved from training only) ----------------
    log("tuning on validation split")
    tune_rows, best = [], {}
    dev_pop = np.asarray(s.train_dev_pos.sum(axis=0)).ravel()
    dev_lpz = _zlog(dev_pop)
    for kind, grid in GRIDS.items():
        for params in grid:
            m = build(kind, params, s).fit(s.train_dev_pos)
            r = run_eval(m, s.train_dev_pos, s.val_users, s.train_dev_pos, s.seen_dev, s.val)
            row = {"model": kind, **params, **r.summary()}
            tune_rows.append(row)
        log(f"  tuned {kind}")
    m = Popular().fit(s.train_dev_pos)
    r = run_eval(m, s.train_dev_pos, s.val_users, s.train_dev_pos, s.seen_dev, s.val)
    tune_rows.append({"model": "pop", **r.summary()})
    tune = pd.DataFrame(tune_rows)
    tune.to_csv(out / "tuning.csv", index=False)
    for kind, grid in GRIDS.items():
        sub = tune[tune["model"] == kind]
        row = sub.loc[sub["ndcg@10"].idxmax()]
        best[kind] = {k: (int(row[k]) if float(row[k]).is_integer() else float(row[k])) for k in grid[0]}
    summary["best_params"] = best
    log(f"best params {best}")

    # operating point of the popularity penalty, chosen on validation
    log("choosing popularity-penalty strength on validation")
    val_curve, op_beta = [], {}
    for kind in ("knn", "als", "ease"):
        m = build(kind, best[kind], s).fit(s.train_dev_pos)
        rows = []
        for b in BETAS:
            r = run_eval(m, s.train_dev_pos, s.val_users, s.train_dev_pos, s.seen_dev, s.val, b, dev_lpz)
            rows.append({"model": kind, "beta": b, **r.summary()})
        val_curve += rows
        base = rows[0]["ndcg@10"]
        op_beta[kind] = max(r["beta"] for r in rows if r["ndcg@10"] >= 0.95 * base)
    pd.DataFrame(val_curve).to_csv(out / "tradeoff_validation.csv", index=False)
    summary["operating_beta"] = op_beta

    # best baseline and best personalised model, by validation NDCG@10
    def val_ndcg(kind):
        return float(tune[tune["model"] == kind]["ndcg@10"].max())

    best_baseline = max(("pop", "genre"), key=val_ndcg)
    best_model = max(("knn", "als", "ease"), key=val_ndcg)
    summary["best_baseline_by_validation"] = best_baseline
    summary["best_model_by_validation"] = best_model

    # ---------------- one scored pass on the test set ----------------
    log("refitting on full history and scoring the test set")
    X = s.train_full_pos
    full_pop = np.asarray(X.sum(axis=0)).ravel()
    lpz = _zlog(full_pop)
    names = {"pop": "Most popular", "genre": "Popular in top genres", "knn": "Item-item kNN (cosine)",
             "als": "Implicit ALS", "ease": "EASE^R"}
    results, fitted = {}, {}
    for kind in ("pop", "genre", "knn", "ease"):
        fitted[kind] = build(kind, best.get(kind, {}), s).fit(X)
        results[kind] = run_eval(fitted[kind], X, s.test_users, X, s.seen_full, s.test)
    als_runs = []
    for seed in (0, 1, 2):
        m = build("als", best["als"], s, seed).fit(X)
        if seed == 0:
            fitted["als"] = m
        als_runs.append(run_eval(m, X, s.test_users, X, s.seen_full, s.test))
    results["als"] = _average(als_runs)
    summary["als_seed_ndcg"] = [float(r.per_user["ndcg"].mean()) for r in als_runs]
    summary["als_seed_ndcg_sd"] = float(np.std(summary["als_seed_ndcg"], ddof=1))

    # penalised variant of the validation-best model
    pen_name = f"{names[best_model]} + popularity penalty (beta={op_beta[best_model]})"
    results["penalised"] = run_eval(fitted[best_model], X, s.test_users, X, s.seen_full, s.test, op_beta[best_model], lpz)
    names["penalised"] = pen_name

    rows = []
    base_nd = results[best_baseline].per_user["ndcg"]
    for key in ("pop", "genre", "knn", "als", "ease", "penalised"):
        r = results[key]
        row = {"model": names[key], **r.summary()}
        for met, col in (("recall", "recall@10"), ("ndcg", "ndcg@10"), ("map", "map@10")):
            lo, hi = bootstrap_ci(r.per_user[met])
            row[f"{col}_ci_lo"], row[f"{col}_ci_hi"] = lo, hi
        d, lo, hi = paired_bootstrap_diff(r.per_user["ndcg"], base_nd)
        row["ndcg_diff_vs_best_baseline"], row["ndcg_diff_lo"], row["ndcg_diff_hi"] = d, lo, hi
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "test_metrics.csv", index=False)
    log("test metrics written")

    # ---------------- accuracy vs coverage / popularity bias curves (test) ----------------
    log("trade-off curves")
    curve = []
    for kind in ("knn", "als", "ease"):
        for b in BETAS:
            r = run_eval(fitted[kind], X, s.test_users, X, s.seen_full, s.test, b, lpz)
            curve.append({"model": names[kind], "beta": b, **r.summary()})
    pd.DataFrame(curve).to_csv(out / "tradeoff_test.csv", index=False)

    # ---------------- activity buckets (test) ----------------
    tp = np.asarray(X.sum(axis=1)).ravel()[s.test_users]
    brow = []
    for key in ("pop", "genre", "knn", "als", "ease"):
        r = results[key]
        for lo, hi, label in BUCKETS:
            sel = (tp >= lo) & (tp < hi)
            brow.append({"model": names[key], "bucket": label, "users": int(sel.sum()),
                         "recall@10": float(r.per_user["recall"][sel].mean()),
                         "ndcg@10": float(r.per_user["ndcg"][sel].mean()),
                         "map@10": float(r.per_user["map"][sel].mean()),
                         "pop_percentile": float(popularity_percentile(full_pop)[r.recs[sel]].mean())})
    pd.DataFrame(brow).to_csv(out / "buckets.csv", index=False)

    # ---------------- cold-start simulation ----------------
    log("cold-start simulation")
    rng = np.random.default_rng(0)
    new_users = np.sort(rng.choice(s.test_users, size=int(0.2 * len(s.test_users)), replace=False))
    keep = np.ones(s.n_users, dtype=np.float32)
    keep[new_users] = 0
    Xc = sp.diags(keep) @ X
    Xc = sp.csr_matrix(Xc)
    Xc.eliminate_zeros()
    cpop = np.asarray(Xc.sum(axis=0)).ravel()
    cold_models = {}
    for kind in ("pop", "genre", "knn", "als", "ease"):
        cold_models[kind] = build(kind, best.get(kind, {}), s).fit(Xc)
    df = s.train_full_df[s.train_full_df["pos"] & s.train_full_df["u"].isin(new_users)]
    df = df.sort_values(["u", "ts", "order"], kind="stable")
    crow = []
    for k in (3, 5, 10, "all"):
        if k == "all":
            hist, seen = X, s.seen_full
        else:
            first = df.groupby("u").head(k)
            hist = sp.csr_matrix((np.ones(len(first), dtype=np.float32), (first["u"], first["i"])), shape=X.shape)
            seen = hist
        for key, m in cold_models.items():
            r = run_eval(m, Xc, new_users, hist, seen, s.test)
            crow.append({"model": names[key], "history_positives": str(k), "users": int(len(new_users)), **r.summary()})
    pd.DataFrame(crow).to_csv(out / "coldstart.csv", index=False)

    # ---------------- A/B test plan ----------------
    (out / "abtest.json").write_text(json.dumps(abtest.plan(), indent=2))

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    from .report import write_results_md

    write_results_md(out)
    from .charts import make_charts

    make_charts(out, ROOT / "docs")
    log(f"done in {summary['runtime_seconds']}s -> {out}")
    return out


def _zlog(pop: np.ndarray) -> np.ndarray:
    lp = np.log1p(pop.astype(np.float64))
    return ((lp - lp.mean()) / lp.std()).astype(np.float32)


def _average(runs):
    from .evaluate import EvalResult

    pu = {k: np.mean([r.per_user[k] for r in runs], axis=0) for k in runs[0].per_user}
    return EvalResult(runs[0].users, pu, runs[0].recs, float(np.mean([r.coverage for r in runs])),
                      float(np.mean([r.pop_pct for r in runs])))


if __name__ == "__main__":
    main()
