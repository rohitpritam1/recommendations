"""Charts for docs/. Colours are the Okabe-Ito colour-blind-safe set."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"Most popular": "#999999", "Popular in top genres": "#56B4E9", "Item-item kNN (cosine)": "#E69F00",
          "Implicit ALS": "#009E73", "EASE^R": "#0072B2"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _color(name: str) -> str:
    return COLORS.get(name, "#CC79A7")


def make_charts(run: Path, docs: Path) -> None:
    docs.mkdir(exist_ok=True)
    t = pd.read_csv(run / "test_metrics.csv")
    base = t[t["model"].isin(COLORS)]

    # 1. metric comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    mets = [("recall@10", "Recall@10"), ("ndcg@10", "NDCG@10"), ("map@10", "MAP@10")]
    w = 0.16
    for j, (_, r) in enumerate(base.iterrows()):
        x = np.arange(3) + (j - 2) * w
        vals = [r[m] for m, _ in mets]
        err = [[r[m] - r[f"{m}_ci_lo"] for m, _ in mets], [r[f"{m}_ci_hi"] - r[m] for m, _ in mets]]
        ax.bar(x, vals, w, yerr=err, capsize=2, color=_color(r["model"]), label=r["model"])
    ax.set_xticks(range(3), [l for _, l in mets])
    ax.set_ylabel("Mean over scored users (bars: 95% interval)")
    ax.set_title("Ranking quality against the full catalogue, last 5 positives held out per user")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(docs / "metric_comparison.png", dpi=150)
    plt.close(fig)

    # 2. accuracy vs coverage and popularity bias
    cur = pd.read_csv(run / "tradeoff_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, xcol, xlabel in ((axes[0], "coverage", "Catalogue coverage (share of movies ever recommended)"),
                             (axes[1], "pop_percentile", "Mean popularity percentile of recommended movies")):
        for name, g in cur.groupby("model", sort=False):
            g = g.sort_values("beta")
            ax.plot(g[xcol], g["ndcg@10"], "-o", ms=4, color=_color(name), label=name)
            ax.annotate("0", (g[xcol].iloc[0], g["ndcg@10"].iloc[0]), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.annotate(f"{g['beta'].iloc[-1]:g}", (g[xcol].iloc[-1], g["ndcg@10"].iloc[-1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        for _, r in base[base["model"].isin(["Most popular", "Popular in top genres"])].iterrows():
            ax.scatter(r[xcol], r["ndcg@10"], marker="s", s=45, color=_color(r["model"]), label=r["model"], zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("NDCG@10")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Accuracy against coverage and popularity bias (lines: popularity penalty beta from 0 up to 2)")
    fig.tight_layout()
    fig.savefig(docs / "accuracy_vs_coverage.png", dpi=150)
    plt.close(fig)

    # 3. activity buckets
    b = pd.read_csv(run / "buckets.csv")
    order = list(dict.fromkeys(b["bucket"]))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.16
    for j, (name, g) in enumerate(b.groupby("model", sort=False)):
        g = g.set_index("bucket").loc[order]
        ax.bar(np.arange(len(order)) + (j - 2) * w, g["ndcg@10"], w, color=_color(name), label=name)
    users = b.drop_duplicates("bucket").set_index("bucket").loc[order, "users"]
    ax.set_xticks(range(len(order)), [f"{o}\n({u} users)" for o, u in zip(order, users)])
    ax.set_xlabel("Positives in the user's training history")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Quality by user activity")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(docs / "activity_buckets.png", dpi=150)
    plt.close(fig)

    # 4. cold start
    c = pd.read_csv(run / "coldstart.csv", dtype={"history_positives": str})
    xs = ["3", "5", "10", "all"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for name, g in c.groupby("model", sort=False):
        g = g.set_index("history_positives").loc[xs]
        ax.plot(range(4), g["ndcg@10"], "-o", color=_color(name), label=name)
    ax.set_xticks(range(4), ["3", "5", "10", "full history"])
    ax.set_xlabel("Positives known for a brand-new user")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Cold-start simulation (20% of scored users removed from training)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(docs / "cold_start.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent
    make_charts(Path(sys.argv[1]), root / "docs")
