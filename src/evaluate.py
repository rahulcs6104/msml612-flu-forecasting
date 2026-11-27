"""Score saved point and quantile forecasts on the original ILI rate scale.

Run `python -m src.evaluate` to score all CSVs in results/predictions/, or
pass specific files: `python -m src.evaluate results/predictions/naive.csv`.
Use --output-dir to choose where the metric tables are saved.
Optional q10/q90 columns enable WIS for the central 80% interval. With these
columns, y_pred must be the median unless a separate q50 column is supplied.
Point-only files keep the original output schema. Mixed comparisons report
blank WIS and n_wis=0 for models without quantiles.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"
KEY = ["split", "origin_epiweek", "target_epiweek", "series", "horizon"]
REQUIRED = KEY + ["region", "age_group", "y_true", "y_pred"]


def weighted_interval_score(y_true, median, q10, q90):
    """Return per-forecast WIS for q10, median and q90 (lower is better).

    Bracher et al. (2021), https://doi.org/10.1371/journal.pcbi.1008618.
    With K=1, alpha=0.2, weights 0.5 and 0.1:
    IS = (q90-q10) + 10*max(q10-y, 0) + 10*max(y-q90, 0)
    WIS = (0.5*abs(y-median) + 0.1*IS) / 1.5.
    Inputs must be finite, equally shaped and on the original rate scale.
    Quantiles are checked without sorting or clipping them.
    """
    y, m, lower, upper = [np.asarray(x, dtype=np.float64) for x in
                          (y_true, median, q10, q90)]
    if not (y.shape == m.shape == lower.shape == upper.shape):
        raise ValueError("WIS inputs must have the same shape")
    if not all(np.isfinite(x).all() for x in (y, m, lower, upper)):
        raise ValueError("WIS inputs must be finite")
    if np.any(lower > m) or np.any(m > upper):
        raise ValueError("Quantiles must satisfy q10 <= median <= q90")
    # Alpha/2 weighting cancels the interval score's tail-penalty factor.
    weighted_interval = (
        0.1 * (upper - lower) + np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    )
    return (0.5 * np.abs(y - m) + weighted_interval) / 1.5


def quantile_scores(frame):
    """Return WIS values, or None for a file without quantile columns."""
    if not {"q10", "q50", "q90"}.intersection(frame.columns):
        return None
    if not {"q10", "q90"}.issubset(frame.columns):
        raise ValueError("Quantile forecasts require both q10 and q90")
    median = "q50" if "q50" in frame.columns else "y_pred"
    columns = ["y_true", median, "q10", "q90"]
    values = [pd.to_numeric(frame[col], errors="raise").to_numpy() for col in columns]
    return weighted_interval_score(*values)


def load_predictions(path):
    """Read the shared prediction format and reject invalid or repeated rows."""
    path = Path(path)
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{path.name}: no prediction rows")
    if frame[REQUIRED].isna().any().any():
        raise ValueError(f"{path.name}: missing values in required columns")

    for col in ["split", "series", "region", "age_group"]:
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{path.name}: empty {col} values")
    for col in ["origin_epiweek", "target_epiweek", "horizon", "y_true", "y_pred"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[col].to_numpy()).all():
            raise ValueError(f"{path.name}: non-finite {col} values")
    for col in ["origin_epiweek", "target_epiweek", "horizon"]:
        if frame[col].mod(1).ne(0).any():
            raise ValueError(f"{path.name}: {col} must contain integers")
        frame[col] = frame[col].astype("int64")
    if not frame["horizon"].isin([1, 2, 3, 4]).all():
        raise ValueError(f"{path.name}: horizon must be between 1 and 4")
    if frame["target_epiweek"].le(frame["origin_epiweek"]).any():
        raise ValueError(f"{path.name}: targets must follow their forecast origin")
    if frame["series"].ne(frame["region"] + "_" + frame["age_group"]).any():
        raise ValueError(f"{path.name}: series does not match region and age_group")
    if frame.duplicated(KEY).any():
        raise ValueError(f"{path.name}: duplicate forecast rows")
    try:
        quantile_scores(frame)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return frame


def check_comparable(predictions):
    """Require matching forecast rows and truths within each shared split."""
    references = {}
    for model, frame in predictions.items():
        for split, part in frame.groupby("split"):
            truth = part.set_index(KEY)["y_true"].sort_index()
            if split not in references:
                references[split] = (model, truth)
                continue
            reference_model, reference = references[split]
            if not truth.index.equals(reference.index):
                raise ValueError(
                    f"{split}: forecast coverage differs between {reference_model} "
                    f"and {model}; evaluate matching rows or score files separately"
                )
            if not np.allclose(truth.to_numpy(), reference.to_numpy(), rtol=1e-5, atol=1e-6):
                raise ValueError(
                    f"{split}: y_true differs between {reference_model} and {model}; "
                    "check the data snapshot and inverse scaling"
                )


def summarize(predictions):
    """Return horizon, age and age-by-horizon MAE/RMSE tables per split/model.

    Each forecast row has equal weight. Overall RMSE is the square root of
    the pooled mean squared error, rather than the mean of subgroup RMSEs.
    Values must already be inverse-transformed; no clipping or scaling is done.
    When quantiles are available, WIS uses the same groups and equal row
    weights. n_wis records the number scored; unavailable WIS stays blank.
    """
    if not predictions:
        raise ValueError("No prediction files supplied")
    check_comparable(predictions)
    frames = []
    has_quantiles = False
    for model, frame in predictions.items():
        error = frame["y_pred"] - frame["y_true"]
        wis = quantile_scores(frame)
        has_quantiles = has_quantiles or wis is not None
        frames.append(frame.assign(
            model=model, abs_error=error.abs(), squared_error=error**2,
            wis=np.nan if wis is None else wis,
        ))
    scored = pd.concat(frames, ignore_index=True)

    def aggregate(columns):
        aggregations = {
            "MAE": ("abs_error", "mean"),
            "MSE": ("squared_error", "mean"),
            "n_forecasts": ("abs_error", "size"),
        }
        if has_quantiles:
            aggregations.update(WIS=("wis", "mean"), n_wis=("wis", "count"))
        table = scored.groupby(columns, sort=True).agg(**aggregations).reset_index()
        table["RMSE"] = np.sqrt(table.pop("MSE"))
        metrics = ["MAE", "RMSE", "n_forecasts"]
        if has_quantiles:
            metrics += ["WIS", "n_wis"]
        return table[columns + metrics]

    by_horizon = aggregate(["split", "model", "horizon"])
    overall = aggregate(["split", "model"]).assign(horizon="all")
    by_horizon = pd.concat([by_horizon, overall], ignore_index=True)
    by_horizon = by_horizon.sort_values(["split", "model"], kind="stable")
    by_age = aggregate(["split", "model", "age_group"])
    by_age_horizon = aggregate(["split", "model", "age_group", "horizon"])
    return {
        "metrics": by_horizon.reset_index(drop=True),
        "metrics_by_age": by_age,
        "metrics_by_age_horizon": by_age_horizon,
    }


def evaluate_files(paths):
    """Load one or more model CSVs; each filename stem is its model name."""
    predictions = {}
    for path in paths:
        path = Path(path)
        if path.stem in predictions:
            raise ValueError(f"Repeated model name: {path.stem}")
        predictions[path.stem] = load_predictions(path)
    return summarize(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Prediction CSVs (default: all models)")
    parser.add_argument("--output-dir", type=Path, default=TABLE_DIR)
    args = parser.parse_args()
    paths = args.files or sorted(PRED_DIR.glob("*.csv"))
    try:
        tables = evaluate_files(paths)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = args.output_dir / f"evaluation_{name}.csv"
        table.to_csv(path, index=False, float_format="%.8f")
        print(f"Saved {path}")
    overall = tables["metrics"].query("horizon == 'all'").drop(columns="horizon")
    print("\nOverall errors (ILI rate percentage points):")
    print(overall.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
