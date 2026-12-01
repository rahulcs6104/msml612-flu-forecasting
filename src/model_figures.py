"""Figures for the model part of the presentation and report.

Run from the repo root:
    python -m src.model_figures
Writes to results/figures/:
    model_architecture.png      block diagram of the transformer
    overfitting_fix.png         validation MAE per epoch, v1 vs the final model
    headline_mae_by_horizon.png test MAE by horizon, final model vs v1 and ARIMA
Numbers come from results/tables/*_history.csv and results/predictions/*.csv.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.data import ROOT

PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
SEEDS = [0, 1, 2]

# Reference palette: categorical slots 1-3, text and grid tokens.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def architecture(path):
    """Left-to-right block diagram: input -> patches -> embeddings -> 3 blocks -> head."""
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    boxes = [
        (0.1, "Input", "55 series\n(11 regions x 5 ages)\nx 52 weeks"),
        (2.15, "Patching", "13 patches of 4 weeks\nper series\n-> 55 x 13 tokens"),
        (4.2, "Embeddings", "patch values + region\n+ age group + position\n+ week of year"),
        (8.45, "Shared head", "one linear layer\nfor all series:\nchange from last week"),
        (10.75, "Forecast", "55 series x 4 weeks\n(or 0.1 / 0.5 / 0.9\nquantiles)"),
    ]
    w, h, y = 1.9, 2.0, 0.8
    for x, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="white", edgecolor=GRID, linewidth=1.5))
        ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="center", fontsize=11,
                color=INK, fontweight="bold")
        ax.text(x + w / 2, y + 0.95, body, ha="center", va="center", fontsize=9, color=MUTED,
                linespacing=1.4)

    # The repeated block: temporal then cross-series attention.
    bx, bw = 6.3, 2.0
    ax.add_patch(FancyBboxPatch((bx, 0.35), bw, 2.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor="#eef4fc", edgecolor=BLUE, linewidth=1.5))
    ax.text(bx + bw / 2, 3.0, "x 3 blocks", ha="center", va="center", fontsize=11, color=INK,
            fontweight="bold")
    inner = [(1.75, "Temporal attention", "within a series,\nacross its 13 patches"),
             (0.55, "Cross-series attention", "across the 55 series,\nat the same patch")]
    for iy, title, body in inner:
        ax.add_patch(FancyBboxPatch((bx + 0.12, iy), bw - 0.24, 1.0,
                                    boxstyle="round,pad=0.02,rounding_size=0.06",
                                    facecolor="white", edgecolor=BLUE, linewidth=1.2))
        ax.text(bx + bw / 2, iy + 0.72, title, ha="center", va="center", fontsize=9.5, color=INK,
                fontweight="bold")
        ax.text(bx + bw / 2, iy + 0.33, body, ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.add_patch(FancyArrowPatch((bx + bw / 2, 1.75), (bx + bw / 2, 1.57), arrowstyle="-|>",
                                 mutation_scale=10, color=BLUE, linewidth=1.2))

    for x0, x1 in [(2.0, 2.15), (4.05, 4.2), (6.1, 6.3), (8.3, 8.45), (10.35, 10.75)]:
        ax.add_patch(FancyArrowPatch((x0, y + h / 2), (x1, y + h / 2), arrowstyle="-|>",
                                     mutation_scale=14, color=MUTED, linewidth=1.5))
    ax.text(6.5, 0.05, "d_model 128, 4 heads, feed-forward 256, dropout 0.2: 806,660 parameters. "
            "Cross-series attention weights are what we analyse for Q1.",
            ha="center", va="bottom", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def overfitting(path):
    """Validation MAE per epoch: v1 (per-series heads, lr 5e-4) vs the final model, 3 seeds."""
    fig, ax = plt.subplots(figsize=(8, 4))
    v1 = pd.read_csv(TABLE_DIR / "transformer_v1_history.csv")
    ax.plot(v1["epoch"], v1["val_mae"], color=ORANGE, linewidth=2)
    best = v1.loc[v1["val_mae"].idxmin()]
    ax.scatter([best["epoch"]], [best["val_mae"]], s=64, color=ORANGE, edgecolor=SURFACE,
               linewidth=2, zorder=3)
    ax.annotate(f"v1 (per-series heads, lr 5e-4)\nbest at epoch {int(best['epoch'])}",
                (v1["epoch"].iloc[-1], v1["val_mae"].iloc[-1]), xytext=(8, -4),
                textcoords="offset points", fontsize=9, color=INK, va="center")

    bests = []
    for s in SEEDS:
        h = pd.read_csv(TABLE_DIR / f"transformer_s{s}_history.csv")
        ax.plot(h["epoch"], h["val_mae"], color=BLUE, linewidth=2, alpha=0.9)
        b = h.loc[h["val_mae"].idxmin()]
        bests.append(int(b["epoch"]))
        ax.scatter([b["epoch"]], [b["val_mae"]], s=64, color=BLUE, edgecolor=SURFACE, linewidth=2,
                   zorder=3)
    last = pd.read_csv(TABLE_DIR / "transformer_s0_history.csv")
    ax.annotate(f"final (shared head, lr 2e-4), 3 seeds\nbest at epochs {', '.join(map(str, sorted(bests)))}",
                (last["epoch"].iloc[-1], last["val_mae"].iloc[-1]), xytext=(8, 0),
                textcoords="offset points", fontsize=9, color=INK, va="center")
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Validation MAE (ILI % points)", color=MUTED)
    ax.set_xlim(0, 80)
    style(ax)
    fig.text(0.01, 0.01, "2018-19 validation season. Dots mark the epoch kept by early stopping.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def mae_by_horizon(name):
    p = pd.read_csv(PRED_DIR / f"{name}.csv")
    p = p[p["split"] == "test"]
    return (p["y_pred"] - p["y_true"]).abs().groupby(p["horizon"]).mean()


def headline(path):
    """Test MAE by horizon: final model (mean and SD over seeds) vs v1 and ARIMA."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    h = np.arange(1, 5)
    final = pd.concat([mae_by_horizon(f"transformer_s{s}") for s in SEEDS], axis=1)
    series = [
        ("ARIMA", mae_by_horizon("arima"), ORANGE, None),
        ("Transformer v1", mae_by_horizon("transformer_v1"), AQUA, None),
        ("Final model", final.mean(axis=1), BLUE, final.std(axis=1)),
    ]
    for label, y, color, sd in series:
        ax.plot(h, y.to_numpy(), color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)
        if sd is not None:
            ax.errorbar(h, y.to_numpy(), yerr=sd.to_numpy(), fmt="none", ecolor=color,
                        elinewidth=2, capsize=0)
        ax.annotate(f"{label}  {y.iloc[-1]:.3f}", (4, y.iloc[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xticks(h, [f"{i} wk" for i in h])
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0, None)
    ax.set_xlabel("Forecast horizon", color=MUTED)
    ax.set_ylabel("Test MAE (ILI % points)", color=MUTED)
    style(ax)
    fig.text(0.01, 0.01, "Test seasons 2022-23 to 2025-26, all 55 series. Final model: mean of 3 seeds, "
             "bars = 1 SD.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    architecture(FIG_DIR / "model_architecture.png")
    overfitting(FIG_DIR / "overfitting_fix.png")
    headline(FIG_DIR / "headline_mae_by_horizon.png")
    print("wrote model_architecture.png, overfitting_fix.png, headline_mae_by_horizon.png")


if __name__ == "__main__":
    main()
