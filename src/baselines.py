"""Naive, seasonal naive and ARIMA baselines.

Run `python -m src.baselines` from the repo root. Writes one predictions file
per model to results/predictions/ (shared format, see plan) and a metric
table to results/tables/baseline_metrics.csv.

`python -m src.baselines --series totals` runs the same baselines on the 11
region all-ages totals instead (files end in `_totals` and go to
results/predictions/experiments/). These are what the no-age transformer is
compared against.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

from src.data import ROOT, SPLITS, load_processed, load_totals, split_series

PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"

H = 4
SEASON = 52
EVAL_SPLITS = ["test", "covid"]

# Weekly seasonality with Fourier terms, period = 365.25 / 7 weeks.
PERIOD = 365.25 / 7
N_HARMONICS = 3
ARIMA_ORDERS = [(p, d, q) for p in (1, 2, 3) for d in (0, 1) for q in (0, 1)]
# The default limit (50 iterations) left 18 of 55 chosen fits unconverged.
MAXITER = 1000


def origins_for(df, split):
    """Row positions t where weeks t+1 .. t+H all fall inside the split."""
    start, end = SPLITS[split]
    weeks = df.index.to_numpy()
    return [
        t
        for t in range(len(df) - H)
        if weeks[t + 1] >= start and weeks[t + H] <= end
    ]


def to_rows(df, split, t, series, preds):
    """Prediction rows in the shared long format for one origin and series."""
    weeks = df.index.to_numpy()
    region, age = split_series(series)
    truth = df[series].to_numpy()
    return [
        {
            "split": split,
            "origin_epiweek": weeks[t],
            "target_epiweek": weeks[t + h],
            "series": series,
            "region": region,
            "age_group": age,
            "horizon": h,
            "y_true": truth[t + h],
            "y_pred": preds[h - 1],
        }
        for h in range(1, H + 1)
    ]


def naive(df):
    rows = []
    for split in EVAL_SPLITS:
        for t in origins_for(df, split):
            for s in df.columns:
                last = df[s].iat[t]
                rows += to_rows(df, split, t, s, [last] * H)
    return pd.DataFrame(rows)


def seasonal_naive(df):
    """Same week one season (52 weeks) earlier."""
    rows = []
    for split in EVAL_SPLITS:
        for t in origins_for(df, split):
            for s in df.columns:
                values = df[s].to_numpy()
                preds = [values[t + h - SEASON] for h in range(1, H + 1)]
                rows += to_rows(df, split, t, s, preds)
    return pd.DataFrame(rows)


def fourier_terms(n):
    t = np.arange(n)
    cols = []
    for k in range(1, N_HARMONICS + 1):
        cols.append(np.sin(2 * np.pi * k * t / PERIOD))
        cols.append(np.cos(2 * np.pi * k * t / PERIOD))
    return np.column_stack(cols)


def fit_arima(y_train, exog_train):
    """Pick (p, d, q) by AIC on the training weeks.

    Orders whose likelihood optimization does not converge are skipped, so the
    chosen model is always a converged fit. Returns the best result and a list
    of messages about skipped orders and other warnings.
    """
    best, notes = None, []
    for order in ARIMA_ORDERS:
        trend = "c" if order[1] == 0 else "n"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                res = ARIMA(y_train, exog=exog_train, order=order, trend=trend).fit(
                    method_kwargs={"maxiter": MAXITER}
                )
            except (ValueError, np.linalg.LinAlgError) as e:
                notes.append(f"{order} failed: {e}")
                continue
        if not res.mle_retvals["converged"]:
            notes.append(f"{order} did not converge in {MAXITER} iterations, skipped")
            continue
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                notes.append(f"{order} {w.category.__name__}: {str(w.message).splitlines()[0]}")
        if best is None or res.aic < best.aic:
            best = res
    if best is None:
        raise RuntimeError("no ARIMA order converged")
    return best, notes


def arima(df):
    """ARIMA on log1p(rate) with Fourier seasonality, refiltered (not refit) at each origin."""
    train_end = df.index.get_loc(SPLITS["train"][1]) + 1
    exog = fourier_terms(len(df))
    rows, orders = [], []

    for i, s in enumerate(df.columns, 1):
        y = np.log1p(df[s].to_numpy())
        res, notes = fit_arima(y[:train_end], exog[:train_end])
        full = res.apply(y, exog=exog)
        orders.append(
            {
                "series": s,
                "order": res.model.order,
                "aic": round(res.aic, 2),
                "iterations": res.mle_retvals.get("iterations"),
                "converged": res.mle_retvals["converged"],
            }
        )

        for split in EVAL_SPLITS:
            for t in origins_for(df, split):
                fc = full.get_prediction(start=t + 1, end=t + H, dynamic=True)
                preds = np.expm1(fc.predicted_mean)
                rows += to_rows(df, split, t, s, np.clip(preds, 0, None))
        print(f"  ARIMA {i}/{len(df.columns)} {s}: order {res.model.order}")
        for n in notes:
            print(f"    {n}")

    return pd.DataFrame(rows), pd.DataFrame(orders).set_index("series")


def summarize(preds_by_model):
    """MAE / RMSE per model, split and horizon, plus a per-age-group table."""
    frames = []
    for name, preds in preds_by_model.items():
        p = preds.assign(model=name, err=preds["y_pred"] - preds["y_true"])
        frames.append(p)
    allp = pd.concat(frames)

    def agg(g):
        return pd.Series({"MAE": g["err"].abs().mean(), "RMSE": np.sqrt((g["err"] ** 2).mean())})

    by_horizon = allp.groupby(["split", "model", "horizon"]).apply(agg, include_groups=False)
    overall = allp.groupby(["split", "model"]).apply(agg, include_groups=False)
    overall = overall.assign(horizon="all").set_index("horizon", append=True)
    table = pd.concat([by_horizon, overall]).sort_index().round(4)

    by_age = (
        allp.groupby(["split", "model", "age_group"]).apply(agg, include_groups=False).round(4)
    )
    return table, by_age


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--series", choices=["ages", "totals"], default="ages",
                   help="the 55 age-group series (default) or the 11 region totals")
    args = p.parse_args()

    df = load_processed()
    suffix, pred_dir = "", PRED_DIR
    if args.series == "totals":
        # Kept out of the main folder so evaluate.py's combined table only has
        # models of the 55 age-group series.
        df, suffix, pred_dir = load_totals(df), "_totals", PRED_DIR / "experiments"
    pred_dir.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    preds = {f"naive{suffix}": naive(df), f"seasonal_naive{suffix}": seasonal_naive(df)}
    print(f"Fitting ARIMA for {df.shape[1]} series...")
    preds[f"arima{suffix}"], orders = arima(df)

    for name, pr in preds.items():
        pr.to_csv(pred_dir / f"{name}.csv", index=False)

    orders.to_csv(TABLE_DIR / f"arima_orders{suffix}.csv")
    table, by_age = summarize(preds)
    table.to_csv(TABLE_DIR / f"baseline_metrics{suffix}.csv")
    print(table.xs("all", level="horizon"))
    if args.series == "ages":
        by_age.to_csv(TABLE_DIR / "baseline_metrics_by_age.csv")
        print(by_age.xs("test", level="split"))


if __name__ == "__main__":
    main()
