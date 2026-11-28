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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=list(SWEEP), choices=list(SWEEP))
    p.add_argument("--workers", type=int, default=3, help="runs at the same time on one GPU")
    p.add_argument("--table", action="store_true", help="only rebuild the summary table")
    args = p.parse_args()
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
