"""Extra figures for the final report.

Run from the repo root:
    python -m src.report_figures
Writes to results/figures/report/:
    architecture_comparison.png  PatchTST and our model side by side
    test_mae_all_models.png      test MAE by horizon for every model
    q1_attention_vs_lag.png      cross-series attention direction next to the lag check
Numbers come from results/tables/final/evaluation_summary.csv,
results/tables/q1/attention_vs_lag_overall.csv and results/tables/lag_correlation_summary.csv.
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.data import ROOT

TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures" / "report"

# Same colours as src/model_figures.py so the report figures match.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LIGHT_BLUE, GREY_BOX = "#eaf2fc", "#f4f4f2"


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def box(ax, x, y, w, h, title, body, new=False):
    face, edge = (LIGHT_BLUE, BLUE) if new else (GREY_BOX, "#c9c8c3")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.4))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5,
            color=INK, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=8.3,
            color=MUTED, linespacing=1.35)


def arrow(ax, x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=11,
                                 color=MUTED, linewidth=1.1))


def architecture_comparison(path):
    """Two top-to-bottom stacks with matching rows. Blue boxes are where our model differs."""
    fig, ax = plt.subplots(figsize=(8.6, 8.8))
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 13.6)
    ax.axis("off")

    w, h, gap = 4.0, 1.15, 0.45
    lx, rx = 0.1, 4.5
    ax.text(lx + w / 2, 13.35, "PatchTST (Nie et al., 2023)", ha="center",
            fontsize=11.5, fontweight="bold", color=INK)
    ax.text(rx + w / 2, 13.35, "Our model", ha="center", fontsize=11.5, fontweight="bold",
            color=INK)

    rows = [  # (left title, left body, right title, right body, right differs?)
        ("Input", "one series at a time, 52 weeks\n(the 55 series never see each other)",
         "Input", "all 55 series together, 52 weeks\n(11 regions x 5 age groups)", True),
        ("Scaling", "log(1 + rate), training-season z-score,\nthen mean / std of each input window",
         "Scaling", "log(1 + rate), training-season z-score\n(no per-window scaling)", True),
        ("Patching", "13 patches of 4 weeks,\nlinear layer to 128-d tokens",
         "Patching", "55 x 13 patches of 4 weeks,\nlinear layer to 128-d tokens", False),
        ("Embeddings", "+ sine/cosine patch position",
         "Embeddings", "+ region + age group + patch position\n+ week of year", True),
    ]
    y = 12.9
    for lt, lb, rt, rb, new in rows:
        y -= h
        box(ax, lx, y, w, h, lt, lb)
        box(ax, rx, y, w, h, rt, rb, new=new)
        arrow(ax, lx + w / 2, y, y - gap)
        arrow(ax, rx + w / 2, y, y - gap)
        y -= gap

    # Encoder blocks. PatchTST has one attention layer per block, ours has two.
    bh = 2.9
    y -= bh
    ax.add_patch(FancyBboxPatch((lx, y), w, bh, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="white", edgecolor="#c9c8c3", linewidth=1.4))
    ax.text(lx + w / 2, y + bh - 0.2, "x 3 encoder layers", ha="center", va="top",
            fontsize=9.5, fontweight="bold", color=INK)
    box(ax, lx + 0.12, y + 0.55, w - 0.24, 1.5, "Temporal attention + feed-forward",
        "each series attends over its own\n13 patches (BatchNorm, pre-norm)")

    ax.add_patch(FancyBboxPatch((rx, y), w, bh, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="white", edgecolor=BLUE, linewidth=1.4))
    ax.text(rx + w / 2, y + bh - 0.2, "x 3 blocks", ha="center", va="top", fontsize=9.5,
            fontweight="bold", color=INK)
    box(ax, rx + 0.12, y + 1.3, w - 0.24, 0.95, "Temporal attention + feed-forward",
        "each series over its 13 patches")
    box(ax, rx + 0.12, y + 0.12, w - 0.24, 0.95, "Cross-series attention + feed-forward",
        "all 55 series at the same patch", new=True)
    arrow(ax, rx + w / 2, y + 1.3, y + 1.07)
    arrow(ax, lx + w / 2, y, y - gap)
    arrow(ax, rx + w / 2, y, y - gap)
    y -= gap

    tail = [
        ("Head", "flatten, one linear layer shared by\nall series, predicts the 4 weeks",
         "Head", "LayerNorm, flatten, one shared linear layer;\npredicts the change from the last week", True),
        ("Output", "4 weeks for that series\n(scaling undone)",
         "Output", "55 series x 4 weeks, or the\n0.1 / 0.5 / 0.9 quantiles", True),
    ]
    for i, (lt, lb, rt, rb, new) in enumerate(tail):
        y -= h
        box(ax, lx, y, w, h, lt, lb)
        box(ax, rx, y, w, h, rt, rb, new=new)
        if i == 0:
            arrow(ax, lx + w / 2, y, y - gap)
            arrow(ax, rx + w / 2, y, y - gap)
            y -= gap

    ax.add_patch(FancyBboxPatch((0.45, 0.05), 0.3, 0.22, boxstyle="round,pad=0.01",
                                facecolor=LIGHT_BLUE, edgecolor=BLUE, linewidth=1.2))
    ax.text(0.9, 0.16, "= what we changed or added.  Both models: d_model 128, 4 heads, feed-forward 256, "
            "3 layers, dropout 0.2.", va="center", fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def test_mae_all_models(path):
    s = pd.read_csv(TABLE_DIR / "final" / "evaluation_summary.csv")
    s = s[(s.split == "test") & (s.horizon != "all")].copy()
    s["horizon"] = s.horizon.astype(int)
    models = [  # (name in the table, label, colour, line style)
        ("seasonal_naive", "Seasonal naive", "#a3a29d", ":"),
        ("naive", "Naive", "#7a7974", "--"),
        ("arima", "ARIMA", ORANGE, "-"),
        ("patchtst", "PatchTST (3 seeds)", AQUA, "-"),
        ("transformer", "Our model (3 seeds)", BLUE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, label, colour, ls in models:
        d = s[s.model == name].sort_values("horizon")
        ax.plot(d.horizon, d.MAE_mean, ls, color=colour, linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", label=label)
        if d.MAE_std.notna().any():
            ax.errorbar(d.horizon, d.MAE_mean, yerr=d.MAE_std, fmt="none", ecolor=colour,
                        elinewidth=1.2, capsize=3)
    style(ax)
    ax.set_xticks([1, 2, 3, 4], ["1 wk", "2 wk", "3 wk", "4 wk"])
    ax.set_xlim(0.85, 4.15)
    ax.set_ylim(0, 0.21)
    ax.set_xlabel("Forecast horizon", color=MUTED)
    ax.set_ylabel("Test MAE (ILI % points)", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def q1_attention_vs_lag(path):
    att = pd.read_csv(TABLE_DIR / "q1" / "attention_vs_lag_overall.csv")
    lag = pd.read_csv(TABLE_DIR / "lag_correlation_summary.csv")
    ages = [("age0_4", "0-4"), ("age5_24", "5-24")]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    width = 0.36
    for i, (age, label) in enumerate(ages):
        r = att[att.young_age == age].iloc[0]
        a1.bar(i - width / 2 - 0.01, r.older_attends_younger_mean, width,
               yerr=r.older_attends_younger_std, color=BLUE, capsize=3, ecolor=MUTED,
               label="65+ attends to the younger group" if i == 0 else None)
        a1.bar(i + width / 2 + 0.01, r.younger_attends_older_mean, width,
               yerr=r.younger_attends_older_std, color=ORANGE, capsize=3, ecolor=MUTED,
               label="younger group attends to 65+" if i == 0 else None)
    a1.axhline(1 / 55, color=MUTED, linestyle="--", linewidth=1)
    a1.text(1.62, 1 / 55 + 0.0012, "even split\nover 55 series", va="bottom", fontsize=8,
            color=MUTED)
    a1.set_xticks([0, 1], [a[1] for a in ages])
    a1.set_xlim(-0.6, 1.95)
    a1.set_ylabel("Mean attention weight, same region", color=MUTED)
    a1.set_title("Model: cross-series attention (test seasons)", fontsize=10, color=INK)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.set_ylim(0, 0.03)
    style(a1)

    test = lag[lag.period == "test"]
    shares = []
    for age, _ in ages:
        row = test[test.age_group == age]
        shares.append(100 * float(row.share_leads.iloc[0]))
    bars = a2.bar([0, 1], shares, 0.55, color="#8fb8e8")
    for b, v in zip(bars, shares):
        a2.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=9,
                color=INK)
    a2.set_xticks([0, 1], [a[1] for a in ages])
    a2.set_ylim(0, 110)
    a2.set_ylabel("Region-seasons where the group\nleads 65+ (%)", color=MUTED)
    a2.set_title("Data: lag correlation (44 test region-seasons)", fontsize=10, color=INK)
    style(a2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    architecture_comparison(FIG_DIR / "architecture_comparison.png")
    test_mae_all_models(FIG_DIR / "test_mae_all_models.png")
    q1_attention_vs_lag(FIG_DIR / "q1_attention_vs_lag.png")
    print(f"wrote 3 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
