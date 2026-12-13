"""Turn a run folder's CSV files into results.md (tables the README copies from)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _md(df: pd.DataFrame, floats: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:.{floats}f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results_md(run: Path) -> None:
    summ = json.loads((run / "summary.json").read_text())
    t = pd.read_csv(run / "test_metrics.csv")
    main = t[["model", "recall@10", "ndcg@10", "map@10", "coverage", "pop_percentile"]]
    ci = t[["model", "ndcg@10", "ndcg@10_ci_lo", "ndcg@10_ci_hi", "ndcg_diff_vs_best_baseline", "ndcg_diff_lo", "ndcg_diff_hi"]]
    raw = pd.read_csv(run / "buckets.csv")
    order = list(dict.fromkeys(raw["bucket"]))
    b = raw.pivot(index="bucket", columns="model", values="ndcg@10").loc[order]
    users = raw.drop_duplicates("bucket").set_index("bucket")["users"]
    b.insert(0, "users", users)
    b = b.reset_index()
    c = pd.read_csv(run / "coldstart.csv").pivot(index="model", columns="history_positives", values="ndcg@10")
    c = c[[x for x in ("3", "5", "10", "all") if x in c.columns]].reset_index()
    tune = pd.read_csv(run / "tuning.csv")
    best = tune.loc[tune.groupby("model")["ndcg@10"].idxmax()]
    parts = [
        f"# Results of run {summ['run']}",
        f"Protocol SHA-256: `{summ['protocol_sha256']}`",
        f"Scored users {summ['n_test_users']}, held-out positives {summ['n_test_positives']}, "
        f"validation users {summ['n_val_users']}, runtime {summ['runtime_seconds']}s.",
        f"Best baseline by validation: `{summ['best_baseline_by_validation']}`. Best model by validation: `{summ['best_model_by_validation']}`.",
        "## Test metrics (full-catalogue ranking, top 10)", _md(main),
        "## NDCG@10 with 95% bootstrap intervals, and paired difference against the best baseline", _md(ci),
        "## NDCG@10 by user activity (training positives)", _md(b),
        "## Cold-start simulation, NDCG@10 by number of history positives", _md(c),
        "## Best validation configuration per model", _md(best.dropna(axis=1, how="all")),
        "## Test trade-off curves", _md(pd.read_csv(run / "tradeoff_test.csv")),
        "## A/B test plan", "```json\n" + (run / "abtest.json").read_text() + "\n```",
        f"ALS seeds NDCG@10: {summ['als_seed_ndcg']} (sd {summ['als_seed_ndcg_sd']:.5f})",
        f"Best parameters: `{json.dumps(summ['best_params'])}`, operating beta per model: `{json.dumps(summ['operating_beta'])}`",
    ]
    (run / "results.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
