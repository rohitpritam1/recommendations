"""Follow-up analysis added after run 2 (see Amendment 2 in eval/PROTOCOL.md).

It reuses the settings chosen in a finished run (read from its summary.json), refits on the full history and writes
a NEW folder `results/followup_<UTC time>/`. Nothing in the finished run is touched. It adds:
  - paired bootstrap differences (EASE^R vs ALS, penalised vs unpenalised EASE^R, penalised EASE^R vs the baseline),
  - a finer popularity-penalty grid between 1.5 and 2 (chosen on validation with the same 95% rule),
  - the same comparison split by number of known positives (under 10, 10 or more),
  - the A/B plan restated for existing users with 10 or more positives,
  - fit and scoring times for EASE^R.
Run:  python -m recs.followup [results/run_<stamp>]
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import abtest
from .data import make_split
from .metrics import paired_bootstrap_diff, popularity_percentile
from .models import EASE
from .run import ROOT, _zlog, build, log, run_eval

FINE_BETAS = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
MIN_POSITIVES = 10


def _diff_row(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    d, lo, hi = paired_bootstrap_diff(a, b)
    return {"comparison": name, "ndcg_diff": d, "ci_lo": lo, "ci_hi": hi, "users": int(len(a))}


def main(run_dir: Path) -> Path:
    summ = json.loads((run_dir / "summary.json").read_text())
    best = summ["best_params"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = ROOT / "results" / f"followup_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    s = make_split()
    X, Xd = s.train_full_pos, s.train_dev_pos
    lpz, dev_lpz = _zlog(np.asarray(X.sum(axis=0)).ravel()), _zlog(np.asarray(Xd.sum(axis=0)).ravel())
    beta0 = summ["operating_beta"]["ease"]

    # finer penalty grid, chosen on validation with the same rule as the protocol
    log("finer penalty grid on validation")
    mv = build("ease", best["ease"], s).fit(Xd)
    val = []
    for b in [0] + FINE_BETAS:
        r = run_eval(mv, Xd, s.val_users, Xd, s.seen_dev, s.val, b, dev_lpz)
        val.append({"beta": b, **r.summary()})
    val = pd.DataFrame(val)
    base = val.loc[val["beta"] == 0, "ndcg@10"].iloc[0]
    beta_fine = float(val[(val["ndcg@10"] >= 0.95 * base) & (val["beta"] > 0)]["beta"].max())
    val.to_csv(out / "beta_fine_validation.csv", index=False)

    # test side: fit once, time it, score
    log("fitting on full history")
    t = time.time()
    me = build("ease", best["ease"], s).fit(X)
    fit_s = time.time() - t
    t = time.time()
    me.scores(X[s.test_users[:1000]])
    score_s = time.time() - t
    ease_r = run_eval(me, X, s.test_users, X, s.seen_full, s.test)
    rows = []
    pen = {}
    for b in sorted({beta0, beta_fine, *FINE_BETAS}):
        pen[b] = run_eval(me, X, s.test_users, X, s.seen_full, s.test, b, lpz)
        rows.append({"beta": b, **pen[b].summary()})
    pd.DataFrame(rows).to_csv(out / "beta_fine_test.csv", index=False)

    log("ALS seeds and baseline")
    als_users = []
    for seed in (0, 1, 2):
        m = build("als", best["als"], s, seed).fit(X)
        als_users.append(run_eval(m, X, s.test_users, X, s.seen_full, s.test).per_user["ndcg"])
    als_nd = np.mean(als_users, axis=0)
    genre = run_eval(build("genre", best["genre"], s).fit(X), X, s.test_users, X, s.seen_full, s.test)

    nd = ease_r.per_user["ndcg"]
    nd_pen = pen[beta0].per_user["ndcg"]
    base_nd = genre.per_user["ndcg"]
    hist_pos = np.asarray(X.sum(axis=1)).ravel()[s.test_users]
    elig = hist_pos >= MIN_POSITIVES
    paired = [
        _diff_row("EASE^R minus ALS (mean of 3 seeds), all scored users", nd, als_nd),
        _diff_row(f"EASE^R with penalty (beta {beta0}) minus EASE^R, all scored users", nd_pen, nd),
        _diff_row(f"EASE^R with penalty (beta {beta0}) minus popular in top genre, all scored users", nd_pen, base_nd),
        _diff_row(f"EASE^R with penalty (beta {beta0}) minus popular in top genre, {MIN_POSITIVES}+ positives", nd_pen[elig], base_nd[elig]),
        _diff_row(f"EASE^R with penalty (beta {beta0}) minus popular in top genre, under {MIN_POSITIVES} positives", nd_pen[~elig], base_nd[~elig]),
    ]
    pd.DataFrame(paired).to_csv(out / "paired_differences.csv", index=False)

    # A/B plan for existing users with enough history
    a = dict(abtest.ASSUMPTIONS)
    plan = abtest.plan()
    plan["control"] = "popular in top genre"
    plan["treatment"] = f"EASE^R with popularity penalty (beta {beta0})"
    plan["eligible_share_of_scored_users"] = float(elig.mean())
    plan["eligible_users"] = int(elig.sum())
    plan["offline_ndcg_control_eligible"] = float(base_nd[elig].mean())
    plan["offline_ndcg_treatment_eligible"] = float(nd_pen[elig].mean())
    (out / "abtest_eligible.json").write_text(json.dumps(plan, indent=2))

    # the 0.30 base rate and the weekly user count are still assumptions; keep the minimum-effect range explicit
    info = {
        "source_run": run_dir.name,
        "operating_beta_run2": beta0,
        "operating_beta_fine_grid": beta_fine,
        "ease_fit_seconds": round(fit_s, 2),
        "ease_score_1000_users_seconds": round(score_s, 3),
        "ease_matrix_mb_float32": round(me.B.nbytes / 1e6, 1),
        "n_items": s.n_items,
        "ab_assumptions": a,
    }
    (out / "followup.json").write_text(json.dumps(info, indent=2))
    log(f"done -> {out}")
    return out


if __name__ == "__main__":
    runs = sorted(p for p in (ROOT / "results").glob("run_*"))
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else runs[-1])
