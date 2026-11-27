"""Lag correlation between each younger age group and 65+.

A simple non-learned check for question 1 (do younger groups lead?), to compare
with the cross-series attention weights. For every region and flu season we
shift the 65+ series against a younger series and find the lag with the highest
correlation. corr(young[t], old[t + k]) peaking at k > 0 means the younger group
leads 65+ by k weeks.

Correlations use log1p(rate), the same scale the models see, and are computed
within one season at a time so the lag reflects that season's epidemic and not
the shared yearly cycle. COVID seasons are left out.

Run `python -m src.lag_analysis`. Writes results/tables/lag_correlation.csv
(one row per region, season and age group), lag_correlation_summary.csv,
lag_correlation_by_region.csv and results/figures/lag_correlation_vs_65plus.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import AGE_GROUPS, REGIONS, ROOT, SPLITS, load_processed

TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

MAX_LAG = 8
TARGET = "age65plus"
YOUNGER = [a for a in AGE_GROUPS if a != TARGET]
PERIODS = {
    "train_val": (SPLITS["train"][0], SPLITS["val"][1]),  # 2009-10 to 2018-19
    "test": SPLITS["test"],  # 2022-23 to 2025-26
}
AGE_LABELS = {"age0_4": "0-4", "age5_24": "5-24", "age25_49": "25-49", "age50_64": "50-64"}
AGE_COLORS = {"age0_4": "#2a78d6", "age5_24": "#eb6834", "age25_49": "#1baf7a", "age50_64": "#eda100"}


def season_of(epiweek):
    """Start year of the flu season (week 40 to week 39)."""
    year, week = divmod(int(epiweek), 100)
    return year if week >= 40 else year - 1


def lagged_corr(x, y, k):
    """Correlation of x[t] with y[t + k]."""
    if k >= 0:
        a, b = x[: len(x) - k], y[k:]
    else:
        a, b = x[-k:], y[: len(y) + k]
    return np.corrcoef(a, b)[0, 1]


def lag_table(df):
    lags = np.arange(-MAX_LAG, MAX_LAG + 1)
    rows = []
    for period, (start, end) in PERIODS.items():
        part = np.log1p(df.loc[start:end])
        seasons = part.index.map(season_of)
        for season in sorted(set(seasons)):
            block = part[seasons == season]
            for region in REGIONS:
                old = block[f"{region}_{TARGET}"].to_numpy()
                for age in YOUNGER:
                    young = block[f"{region}_{age}"].to_numpy()
                    corrs = np.array([lagged_corr(young, old, k) for k in lags])
                    best = int(np.argmax(corrs))
                    row = {
                        "period": period,
                        "season": f"{season}-{str(season + 1)[2:]}",
                        "region": region,
                        "age_group": age,
                        "best_lag": int(lags[best]),
                        "corr_best": round(corrs[best], 4),
                        "corr_lag0": round(corrs[MAX_LAG], 4),
                    }
                    row.update({f"corr_{k}": c for k, c in zip(lags, corrs)})
                    rows.append(row)
    return pd.DataFrame(rows), lags


def summarize(table, lags):
    corr_cols = [f"corr_{k}" for k in lags]

    def agg(g):
        mean_curve = g[corr_cols].mean().to_numpy()
        return pd.Series(
            {
                "n": len(g),
                "mean_lag": round(g["best_lag"].mean(), 2),
                "median_lag": g["best_lag"].median(),
                "share_leads": round((g["best_lag"] > 0).mean(), 2),
                "share_same": round((g["best_lag"] == 0).mean(), 2),
                "share_lags": round((g["best_lag"] < 0).mean(), 2),
                "pooled_lag": int(lags[np.argmax(mean_curve)]),
                "mean_corr_lag0": round(g["corr_lag0"].mean(), 3),
                "mean_corr_best": round(g["corr_best"].mean(), 3),
            }
        )

    summary = table.groupby(["period", "age_group"]).apply(agg, include_groups=False)
    by_region = (
        table.groupby(["period", "region", "age_group"])["best_lag"]
        .median()
        .unstack("age_group")[YOUNGER]
        .reindex(pd.MultiIndex.from_product([list(PERIODS), REGIONS], names=["period", "region"]))
    )
    return summary, by_region


def plot(table, lags, path):
    """Mean lagged correlation with 65+ for each younger group, both periods."""
    corr_cols = [f"corr_{k}" for k in lags]
    titles = {"train_val": "2009-10 to 2018-19", "test": "Test seasons 2022-23 to 2025-26"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, period in zip(axes, PERIODS):
        part = table[table["period"] == period]
        for age in YOUNGER:
            curve = part.loc[part["age_group"] == age, corr_cols].mean().to_numpy()
            peak = int(np.argmax(curve))
            ax.plot(lags, curve, color=AGE_COLORS[age], lw=2, label=AGE_LABELS[age])
            ax.plot(lags[peak], curve[peak], "o", ms=8, color=AGE_COLORS[age], mec="white", mew=1.5)
        ax.axvline(0, color="#9a9a95", lw=1, ls="--")
        ax.set_xlim(-MAX_LAG - 0.5, MAX_LAG + 0.5)
        ax.set_xticks(range(-MAX_LAG, MAX_LAG + 1, 2))
        ax.set_xlabel("Lag k in weeks (k > 0: younger group leads 65+)")
        ax.set_title(titles[period], loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e3", lw=0.8)
    axes[0].set_ylabel("Mean correlation with 65+")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Age group", frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Lagged correlation of each age group with 65+ (dot = peak)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_processed()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    table, lags = lag_table(df)
    summary, by_region = summarize(table, lags)

    table.round(4).to_csv(TABLE_DIR / "lag_correlation.csv", index=False)
    summary.to_csv(TABLE_DIR / "lag_correlation_summary.csv")
    by_region.to_csv(TABLE_DIR / "lag_correlation_by_region.csv")
    plot(table, lags, FIG_DIR / "lag_correlation_vs_65plus.png")

    pd.set_option("display.width", 140)
    print(summary)
    print("\nMedian best lag by region (weeks, > 0 means the group leads 65+):")
    print(by_region)


if __name__ == "__main__":
    main()
