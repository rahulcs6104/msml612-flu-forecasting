"""Question 2 runs, the no-age model and the cross-attention / COVID ablations.

Each experiment trains the transformer with `src.train` (same settings as the
final full model, plus one change) for 3 seeds and keeps the outputs under
results/predictions/experiments/ and results/experiments/history/, so the
combined table from `src.evaluate` only has models of the 55 age-group series.

    python -m src.experiments run no_young age65plus   # question 2
    python -m src.experiments run totals               # no age groups
    python -m src.experiments run no_cross covid       # ablations
    python -m src.experiments run all
    python -m src.experiments summarize

The full model is trained again here (experiment "full", no changes), so all
the runs that get compared were trained on the same machine. Training on a
CPU and on a GPU gives slightly different models for the same seed. Without
those runs the summary falls back to results/predictions/<full>_s<seed>.csv,
Ashwath's final runs by default (change with --full).
"""
import argparse
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT

PRED_DIR = ROOT / "results" / "predictions"
EXP_DIR = PRED_DIR / "experiments"
HIST_DIR = ROOT / "results" / "experiments" / "history"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"

SEEDS = [0, 1, 2]

# Settings of the final full model, passed to train.py so every experiment
# differs from it in one thing only. The final configuration is the train.py
# defaults, so this stays empty.
FINAL_CONFIG = {}

# What each experiment changes compared with the full model.
EXPERIMENTS = {
    "full": [],  # final model as it is, the reference for everything below
    "no_young": ["--series", "no_young"],  # Q2: 0-4 and 5-24 removed from the input
    "age65plus": ["--series", "age65plus"],  # Q2: only the 11 65+ series
    "totals": ["--series", "totals"],  # no age groups: 11 region totals
    "no_cross": ["--no_cross"],  # ablation: no cross-series attention
    "covid": ["--include_covid"],  # ablation: COVID seasons added to training
}
LABELS = {
    "full": "Full model (55 series)",
    "no_young": "Without 0-4 and 5-24 (33 series)",
    "age65plus": "65+ only (11 series)",
    "no_cross": "No cross-series attention",
    "covid": "COVID seasons in training",
}


def run_name(exp, seed):
    return f"exp_{exp}_s{seed}"


def train_flags():
    """Flags train.py accepts, read from its --help."""
    out = subprocess.run(
        [sys.executable, "-m", "src.train", "--help"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return {tok.strip("[],") for tok in out.split() if tok.startswith("--")}


def run(exps, seeds):
    flags = train_flags()
    for exp in exps:
        needed = [a for a in EXPERIMENTS[exp] if a.startswith("--")]
        missing = [f for f in needed if f not in flags]
        if missing:
            print(f"skip {exp}: train.py has no {', '.join(missing)} flag yet")
            continue
        for seed in seeds:
            name = run_name(exp, seed)
            if (EXP_DIR / f"{name}.csv").exists():
                print(f"skip {name}: already done")
                continue
            config = [x for k, v in FINAL_CONFIG.items() for x in (f"--{k}", str(v))]
            cmd = [sys.executable, "-m", "src.train", "--name", name, "--seed", str(seed), *config, *EXPERIMENTS[exp]]
            print(f"\n== {exp}, seed {seed}: {' '.join(cmd[2:])}", flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            move_outputs(name)


def move_outputs(name):
    """train.py writes to the shared folders; keep experiment runs separate."""
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    moves = [
        (PRED_DIR / f"{name}.csv", EXP_DIR / f"{name}.csv"),
        (TABLE_DIR / f"{name}_history.csv", HIST_DIR / f"{name}_history.csv"),
        (FIG_DIR / f"{name}_loss.png", HIST_DIR / f"{name}_loss.png"),
    ]
    for src, dst in moves:
        if src.exists():
            shutil.move(src, dst)


def load_runs(exp, full):
    """Prediction frames of one experiment, one per seed that exists."""
    paths = [EXP_DIR / f"{run_name(exp, s)}.csv" for s in SEEDS]
    if exp == "full" and not any(p.exists() for p in paths):
        paths = [PRED_DIR / f"{full}_s{s}.csv" for s in SEEDS]
    return [pd.read_csv(p) for p in paths if p.exists()]


def mae_rmse(frame, by):
    err = frame["y_pred"] - frame["y_true"]
    g = err.groupby([frame[c] for c in by]) if by else err.groupby(lambda _: "all")
    return pd.DataFrame({"MAE": g.apply(lambda e: e.abs().mean()), "RMSE": g.apply(lambda e: np.sqrt((e**2).mean()))})


def over_seeds(runs, by):
    """Mean and standard deviation over seeds of MAE / RMSE."""
    per_seed = pd.concat([mae_rmse(r, by) for r in runs], keys=range(len(runs)), names=["seed"])
    level = list(range(1, per_seed.index.nlevels))
    out = per_seed.groupby(level=level).agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["n_seeds"] = len(runs)
    return out


def by_horizon(runs):
    """Rows per horizon plus an 'all' row."""
    h = over_seeds(runs, ["horizon"])
    h.index = h.index.astype(str)
    total = over_seeds(runs, [])
    total.index = ["all"]
    return pd.concat([h, total]).rename_axis("horizon")


def q2_table(full):
    """65+ error on the test seasons for every version that forecasts 65+.

    no_cross is included because it forecasts each series from its own
    history only, so it shows what 65+ gets without any other series.
    """
    frames = {}
    for exp in ["full", "no_young", "age65plus", "no_cross"]:
        runs = [r[(r["split"] == "test") & (r["age_group"] == "age65plus")] for r in load_runs(exp, full)]
        if runs:
            frames[exp] = by_horizon(runs)
        else:
            print(f"  q2: no runs for {exp} yet")
    return pd.concat(frames, names=["model"]) if frames else None


def ablation_table(full):
    """All-series test and COVID-period error for full vs no_cross vs covid.

    The covid model was trained on the COVID seasons, so its COVID-period
    error is in-sample. It is kept in the table but marked.
    """
    frames = {}
    for exp in ["full", "no_cross", "covid"]:
        runs = load_runs(exp, full)
        if runs:
            frames[exp] = over_seeds(runs, ["split"])
        else:
            print(f"  ablation: no runs for {exp} yet")
    if not frames:
        return None
    out = pd.concat(frames, names=["model"])
    out["note"] = ""
    if ("covid", "covid") in out.index:
        out.loc[("covid", "covid"), "note"] = "in-sample (trained on these seasons)"
    return out


def totals_table():
    """No-age transformer vs naive / seasonal naive / ARIMA on the region totals."""
    frames = {}
    for name in ["naive_totals", "seasonal_naive_totals", "arima_totals"]:
        path = EXP_DIR / f"{name}.csv"
        if path.exists():
            r = pd.read_csv(path)
            frames[name] = by_horizon([r[r["split"] == "test"]])
    runs = [r[r["split"] == "test"] for r in load_runs("totals", None)]
    if runs:
        frames["transformer_totals"] = by_horizon(runs)
    else:
        print("  totals: no transformer runs yet")
    return pd.concat(frames, names=["model"]) if frames else None


def plot_q2(table, path):
    colors = {"full": "#2a78d6", "no_young": "#eb6834", "age65plus": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    arima_path = PRED_DIR / "arima.csv"
    if arima_path.exists():
        a = pd.read_csv(arima_path)
        a = a[(a["split"] == "test") & (a["age_group"] == "age65plus")]
        mae = (a["y_pred"] - a["y_true"]).abs().groupby(a["horizon"]).mean()
        ax.plot(mae.index, mae.values, color="#8a8a86", lw=1.5, ls="--", marker="s", ms=5, label="ARIMA")
    models = [m for m in table.index.get_level_values("model").unique() if m in colors]
    for i, exp in enumerate(models):
        part = table.loc[exp].drop(index="all")
        # small sideways shift so overlapping points and error bars stay visible
        x = part.index.astype(int) + (i - (len(models) - 1) / 2) * 0.06
        ax.errorbar(x, part["MAE_mean"], yerr=part["MAE_std"].fillna(0), color=colors[exp], lw=2,
                    marker="o", ms=7, mec="white", mew=1.5, capsize=3, label=LABELS[exp])
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Forecast horizon (weeks ahead)")
    ax.set_ylabel("65+ MAE (percentage points)")
    ax.set_title("65+ error on the test seasons (mean and SD over 3 seeds)", loc="left", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e3", lw=0.8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def summarize(full):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 140)
    q2 = q2_table(full)
    if q2 is not None:
        q2.round(4).to_csv(TABLE_DIR / "q2_65plus_mae.csv")
        plot_q2(q2, FIG_DIR / "q2_65plus_mae.png")
        print("\nQuestion 2, 65+ test error:\n", q2.round(4))
    abl = ablation_table(full)
    if abl is not None:
        abl.round(4).to_csv(TABLE_DIR / "ablation_cross_covid.csv")
        print("\nAblations, all 55 series:\n", abl.round(4))
    tot = totals_table()
    if tot is not None:
        tot.round(4).to_csv(TABLE_DIR / "totals_comparison.csv")
        print("\nRegion totals, test seasons:\n", tot.round(4))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("exps", nargs="+", choices=list(EXPERIMENTS) + ["all"])
    r.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    s = sub.add_parser("summarize")
    s.add_argument("--full", default="transformer",
                   help="if there are no exp_full runs, read the full model from <full>_s<seed>.csv")
    args = p.parse_args()

    if args.cmd == "run":
        run(list(EXPERIMENTS) if "all" in args.exps else args.exps, args.seeds)
    else:
        summarize(args.full)


if __name__ == "__main__":
    main()
