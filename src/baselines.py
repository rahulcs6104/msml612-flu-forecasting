"""Naive, seasonal naive and ARIMA baselines.

Run `python -m src.baselines` from the repo root. Writes one predictions file
per model to results/predictions/ (shared format, see plan) and a metric
table to results/tables/baseline_metrics.csv.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.data import ROOT, SPLITS, load_processed, split_series

PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"

H = 4
SEASON = 52
EVAL_SPLITS = ["test", "covid"]

# Weekly seasonality with Fourier terms, period = 365.25 / 7 weeks.
PERIOD = 365.25 / 7
N_HARMONICS = 3
ARIMA_ORDERS = [(p, d, q) for p in (1, 2, 3) for d in (0, 1) for q in (0, 1)]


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
    """Pick (p, d, q) by AIC on the training weeks."""
    best = None
    for order in ARIMA_ORDERS:
        trend = "c" if order[1] == 0 else "n"
        try:
            res = ARIMA(y_train, exog=exog_train, order=order, trend=trend).fit()
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or res.aic < best.aic:
            best = res
    return best


def arima(df):
    """ARIMA on log1p(rate) with Fourier seasonality, refiltered (not refit) at each origin."""
    train_end = df.index.get_loc(SPLITS["train"][1]) + 1
    exog = fourier_terms(len(df))
    rows, orders = [], {}

    for i, s in enumerate(df.columns, 1):
        y = np.log1p(df[s].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fit_arima(y[:train_end], exog[:train_end])
            full = res.apply(y, exog=exog)
        orders[s] = res.model.order

        for split in EVAL_SPLITS:
            for t in origins_for(df, split):
                fc = full.get_prediction(start=t + 1, end=t + H, dynamic=True)
                preds = np.expm1(fc.predicted_mean)
                rows += to_rows(df, split, t, s, np.clip(preds, 0, None))
        print(f"  ARIMA {i}/{len(df.columns)} {s}: order {orders[s]}")

    return pd.DataFrame(rows), orders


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
    df = load_processed()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    preds = {"naive": naive(df), "seasonal_naive": seasonal_naive(df)}
    print("Fitting ARIMA for 55 series...")
    preds["arima"], orders = arima(df)

    for name, p in preds.items():
        p.to_csv(PRED_DIR / f"{name}.csv", index=False)

    pd.Series(orders, name="order").to_csv(TABLE_DIR / "arima_orders.csv")
    table, by_age = summarize(preds)
    table.to_csv(TABLE_DIR / "baseline_metrics.csv")
    by_age.to_csv(TABLE_DIR / "baseline_metrics_by_age.csv")

    print(table.xs("all", level="horizon"))
    print(by_age.xs("test", level="split"))


if __name__ == "__main__":
    main()
