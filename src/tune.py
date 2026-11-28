"""Tuning sweep on the validation season (2018-19). Test seasons are never used.

Changes one setting at a time around a base configuration, 3 seeds each, by
calling `python -m src.train --tune`. Each run writes its summary to
results/tuning/rows/; runs that already have one are skipped, so the sweep can
be stopped and restarted. `python -m src.tune --table` only rebuilds the
summary table (results/tuning/tuning_table.csv) from those rows.

The model-size and input-length groups double as those two ablations; the
head group compares the shared head with v1's per-series heads at the same
settings.

How a value is picked (to avoid chasing noise on one validation season with
49 windows): within each group, every value whose mean validation MAE is
within one standard deviation (over seeds) of the best mean counts as a tie.
Among the tied values, keep the base value if it is one of them (no change
without clear evidence); otherwise take the one with the fewest parameters,
then the lowest mean. Groups are tuned one at a time, so interactions between
settings are not explored.

Run times in the table come from runs sharing the GPU, so they are not the
time of a single run.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.data import ROOT

TUNE_DIR = ROOT / "results" / "tuning"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
SEEDS = [0, 1, 2]

# Base configuration after the overfitting / schedule fix. BASE keys always
# appear in run names; EXTRA keys only when they differ from their default, so
# names of earlier runs stay the same.
BASE = {"lr": 2e-4, "dropout": 0.2, "weight_decay": 0.05, "d_model": 128, "n_blocks": 3, "L": 52}
EXTRA = {"epochs": 60, "warmup": 5, "patience": 20, "head": "shared"}

# One group per setting; each value is a dict of overrides on BASE / EXTRA.
SWEEP = {
    "lr": [{"lr": v} for v in [1e-4, 2e-4, 5e-4, 1e-3]],
    "dropout": [{"dropout": v} for v in [0.1, 0.2, 0.3]],
    "weight_decay": [{"weight_decay": v} for v in [0.01, 0.05, 0.1]],
    "model_size": [
        {"d_model": 64, "n_blocks": 2},
        {"d_model": 64, "n_blocks": 3},
        {"d_model": 128, "n_blocks": 2},
        {"d_model": 128, "n_blocks": 3},
        {"d_model": 128, "n_blocks": 4},
        {"d_model": 256, "n_blocks": 3},
    ],
    # 28 rather than 26: L must be a multiple of the 4-week patch length.
    "input_length": [{"L": v} for v in [28, 52, 104]],
    # Shared head vs v1's per-series heads, everything else the same.
    "head": [{"head": "shared"}, {"head": "series"}],
    # Longer schedule, in case slower learning rates are cut short at 60 epochs.
    "epochs": [{"epochs": 60}, {"epochs": 100}, {"lr": 1e-4, "epochs": 60}, {"lr": 1e-4, "epochs": 100}],
}


def config(override):
    return {**BASE, **EXTRA, **override}


def fmt(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def run_name(cfg, seed):
    parts = [f"{k}{fmt(cfg[k])}" for k in sorted(BASE)]
    parts += [f"{k}{fmt(cfg[k])}" for k in sorted(EXTRA) if cfg[k] != EXTRA[k]]
    return "tune_" + "_".join(parts) + f"_s{seed}"


def flags(cfg):
    out = []
    for k, v in cfg.items():
        out += [f"--{k}", str(v)]
        if k == "d_model":  # keep the feed-forward width at 2x d_model
            out += ["--d_ff", str(2 * v)]
    return out


def collect_runs():
    """Combine the per-run summaries in results/tuning/rows/ into runs.csv."""
    files = sorted((TUNE_DIR / "rows").glob("*.csv"))
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    if len(runs):
        runs.to_csv(TUNE_DIR / "runs.csv", index=False)
    return runs


def run_one(job):
    group, name, seed, cfg = job
    cmd = [sys.executable, "-m", "src.train", "--tune", "--name", name, "--seed", str(seed), *flags(cfg)]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    status = "ok" if result.returncode == 0 else f"FAILED\n{result.stderr[-2000:]}"
    print(f"[{group}] {name}: {status}", flush=True)
    return result.returncode


def run_sweep(groups, workers):
    """Run every missing (config, seed) pair, `workers` at a time on the same GPU."""
    done = {f.stem for f in (TUNE_DIR / "rows").glob("*.csv")}
    jobs, seen = [], set()
    for group in groups:
        for override in SWEEP[group]:
            cfg = config(override)
            for seed in SEEDS:
                name = run_name(cfg, seed)
                if name not in done and name not in seen:
                    seen.add(name)
                    jobs.append((group, name, seed, cfg))
    print(f"{len(jobs)} runs to do, {workers} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        codes = list(pool.map(run_one, jobs))
    if any(codes):
        print(f"{sum(c != 0 for c in codes)} runs failed", flush=True)


def pick(group_rows):
    """Apply the one-standard-deviation rule (module docstring) to one group."""
    best = group_rows.loc[group_rows["val_mae_mean"].idxmin()]
    tied = group_rows[group_rows["val_mae_mean"] <= best["val_mae_mean"] + best["val_mae_std"]]
    if tied["is_base"].any():
        return tied[tied["is_base"]].index[0]
    return tied.sort_values(["params", "val_mae_mean"]).index[0]


def tables():
    """Mean and spread of best validation MAE over seeds, per group and value."""
    runs = collect_runs()
    if runs.empty:
        return pd.DataFrame()
    runs = runs[runs["name"].str.startswith("tune_")]
    base_cfg = config({})
    out = []
    for group, overrides in SWEEP.items():
        for override in overrides:
            cfg = config(override)
            r = runs[runs["name"].isin([run_name(cfg, s) for s in SEEDS])]
            if r.empty:
                continue
            out.append({
                "group": group,
                **cfg,
                "is_base": cfg == base_cfg,
                "params": int(r["params"].iloc[0]),
                "seeds": len(r),
                "val_mae_mean": r["best_val_mae"].mean(),
                "val_mae_std": r["best_val_mae"].std(ddof=1) if len(r) > 1 else float("nan"),
                "best_epoch_mean": r["best_epoch"].mean(),
                "best_epoch_min": r["best_epoch"].min(),
                "best_epoch_max": r["best_epoch"].max(),
                "seconds_mean_shared_gpu": r["seconds"].mean(),
            })
    table = pd.DataFrame(out)
    if len(table):
        table["picked"] = False
        for group, g in table.groupby("group"):
            if len(g) == len(SWEEP[group]) and (g["seeds"] == len(SEEDS)).all():
                table.loc[pick(g), "picked"] = True
    table.to_csv(TUNE_DIR / "tuning_table.csv", index=False)
    return table


def ablation_tables(table):
    """Model-size, input-length and head ablations from the tuning table.

    Writes results/tables/ablation_<name>.csv and returns them as a dict.
    """
    def group(name):
        g = table[table["group"] == name].copy()
        g["final"] = g["is_base"]
        return g

    size = group("model_size")
    size["model"] = size["d_model"].astype(str) + " x " + size["n_blocks"].astype(str)
    length = group("input_length")
    length["train_windows"] = [training_windows(L) for L in length["L"]]
    head = group("head")

    cols = ["val_mae_mean", "val_mae_std", "best_epoch_min", "best_epoch_max", "final"]
    out = {
        "model_size": size[["model", "d_model", "n_blocks", "params", *cols]],
        "input_length": length[["L", "train_windows", "params", *cols]],
        "head": head[["head", "params", *cols]],
    }
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, t in out.items():
        t.to_csv(TABLE_DIR / f"ablation_{name}.csv", index=False, float_format="%.5f")
    return out


def training_windows(L):
    """Number of training windows for input length L (H = 4)."""
    from src.data import load_processed, make_windows
    return len(make_windows(load_processed(), "train", L, 4)[0])


def ablation_figure(abl, path):
    """Validation MAE (mean and SD over seeds) against model size and input length."""
    import matplotlib.pyplot as plt

    blue, ink, muted, grid = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    panels = [
        (axes[0], abl["model_size"], "params", "model", "Model size", "Parameters (log scale)"),
        (axes[1], abl["input_length"], "L", "L", "Input length", "Input weeks (L)"),
    ]
    for ax, t, x, label, title, xlabel in panels:
        t = t.sort_values(x)
        ax.errorbar(t[x], t["val_mae_mean"], yerr=t["val_mae_std"], fmt="none",
                    ecolor=blue, elinewidth=2, capsize=0, zorder=2)
        for final, face in [(False, "white"), (True, blue)]:
            sel = t[t["final"] == final]
            ax.scatter(sel[x], sel["val_mae_mean"], s=64, facecolor=face, edgecolor=blue,
                       linewidth=2, zorder=3)
        for _, r in t.iterrows():
            ax.annotate(f"{r[label]}", (r[x], r["val_mae_mean"] + r["val_mae_std"]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=ink if r["final"] else muted,
                        fontweight="bold" if r["final"] else "normal")
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel(xlabel, color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=9)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1e5, 5e6)
    axes[0].set_xticks([1e5, 3e5, 1e6, 3e6], ["100k", "300k", "1M", "3M"])
    axes[0].minorticks_off()
    axes[1].set_xticks(abl["input_length"]["L"])
    axes[1].set_xlim(15, 117)
    axes[1].set_ylim(top=0.0885)
    axes[0].set_ylabel("Validation MAE (ILI % points)", color=muted)
    fig.text(0.01, 0.005, "Mean of 3 seeds, bars = 1 SD. 2018-19 validation season. "
             "Filled marker and bold label = final configuration (128 x 3, L = 52).", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=list(SWEEP), choices=list(SWEEP))
    p.add_argument("--workers", type=int, default=3, help="runs at the same time on one GPU")
    p.add_argument("--table", action="store_true", help="only rebuild the summary table")
    p.add_argument("--ablations", action="store_true",
                   help="only write the model-size / input-length / head ablation tables and figure")
    args = p.parse_args()
    if args.ablations:
        abl = ablation_tables(tables())
        ablation_figure(abl, FIG_DIR / "ablation_model_size_input_length.png")
        for name, t in abl.items():
            print(f"\n{name}\n{t.round(4).to_string(index=False)}")
        return
    if not args.table:
        run_sweep(args.groups, args.workers)
    cols = ["group", *BASE, "epochs", "head", "params", "seeds", "val_mae_mean", "val_mae_std",
            "best_epoch_mean", "best_epoch_min", "best_epoch_max", "picked"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        table = tables()
        if len(table):
            print(table[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
