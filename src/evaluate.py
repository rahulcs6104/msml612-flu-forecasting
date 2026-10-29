"""Score saved point forecasts on the original ILI rate scale.

Run `python -m src.evaluate` to score all CSVs in results/predictions/, or
pass specific files: `python -m src.evaluate results/predictions/naive.csv`.
Use --output-dir to choose where the metric tables are saved.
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
    """
    if not predictions:
        raise ValueError("No prediction files supplied")
    check_comparable(predictions)
    frames = []
    for model, frame in predictions.items():
        error = frame["y_pred"] - frame["y_true"]
        frames.append(frame.assign(model=model, abs_error=error.abs(), squared_error=error**2))
    scored = pd.concat(frames, ignore_index=True)

    def aggregate(columns):
        table = scored.groupby(columns, sort=True).agg(
            MAE=("abs_error", "mean"),
            MSE=("squared_error", "mean"),
            n_forecasts=("abs_error", "size"),
        ).reset_index()
        table["RMSE"] = np.sqrt(table.pop("MSE"))
        return table[columns + ["MAE", "RMSE", "n_forecasts"]]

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
