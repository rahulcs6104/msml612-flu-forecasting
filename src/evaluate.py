"""Score saved point and quantile forecasts on the original ILI rate scale.

Run `python -m src.evaluate` to score all CSVs in results/predictions/, or
pass specific files: `python -m src.evaluate results/predictions/naive.csv`.
Use --output-dir to choose where the metric tables are saved.
Optional q10/q90 columns enable WIS for the central 80% interval. With these
columns, y_pred must be the median unless a separate q50 column is supplied.
Point-only files keep the original output schema. Mixed comparisons report
blank WIS and n_wis=0 for models without quantiles.

For final comparisons, add --comparison. Runs named <model>_s<seed>.csv are
summarized as mean and sample standard deviation across seeds. Single-run
baselines retain their score with blank standard deviations. --prediction-ref
reads top-level prediction CSVs from a fetched Git branch or commit without
checking it out. Example:
python -m src.evaluate --comparison --prediction-ref origin/ashwath/training-fix
Use a separate --output-dir to preserve earlier metric tables.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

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
    return validate_predictions(pd.read_csv(path), path.name)


def validate_predictions(frame, source):
    """Validate predictions from either a local CSV or a Git blob."""
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{source}: no prediction rows")
    if frame[REQUIRED].isna().any().any():
        raise ValueError(f"{source}: missing values in required columns")

    for col in ["split", "series", "region", "age_group"]:
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"{source}: empty {col} values")
    for col in ["origin_epiweek", "target_epiweek", "horizon", "y_true", "y_pred"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(frame[col].to_numpy()).all():
            raise ValueError(f"{source}: non-finite {col} values")
    for col in ["origin_epiweek", "target_epiweek", "horizon"]:
        if frame[col].mod(1).ne(0).any():
            raise ValueError(f"{source}: {col} must contain integers")
        frame[col] = frame[col].astype("int64")
    if not frame["horizon"].isin([1, 2, 3, 4]).all():
        raise ValueError(f"{source}: horizon must be between 1 and 4")
    if frame["target_epiweek"].le(frame["origin_epiweek"]).any():
        raise ValueError(f"{source}: targets must follow their forecast origin")
    if frame["series"].ne(frame["region"] + "_" + frame["age_group"]).any():
        raise ValueError(f"{source}: series does not match region and age_group")
    if frame.duplicated(KEY).any():
        raise ValueError(f"{source}: duplicate forecast rows")
    try:
        quantile_scores(frame)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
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


def summarize(predictions, include_seasons=False):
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
    if include_seasons:
        scored["season"] = forecast_seasons(scored["target_epiweek"])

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
    tables = {
        "metrics": by_horizon.reset_index(drop=True),
        "metrics_by_age": by_age,
        "metrics_by_age_horizon": by_age_horizon,
    }
    if include_seasons:
        tables["metrics_by_season"] = aggregate(["split", "model", "season"])
        tables["metrics_by_season_horizon"] = aggregate(["split", "model", "season", "horizon"])
    return tables


def forecast_seasons(epiweeks):
    """Label target weeks by flu season (week 40 through the next week 39)."""
    year = epiweeks // 100 - (epiweeks % 100 < 40).astype(int)
    return year.astype(str) + "-" + ((year + 1) % 100).astype(str).str.zfill(2)


def summarize_seeds(table):
    """Average run-level scores; spread is sample SD, never pooled RMSE.

    Deterministic baselines have n_runs=1, no seed_ids and undefined SD.
    Reject missing runs within any group and inconsistent forecast counts.
    """
    frame = table.copy()
    names = frame["model"].drop_duplicates()
    families, seeds = {}, {}
    for name in names:
        match = re.fullmatch(r"(.+)_s(\d+)", name)
        families[name] = match.group(1) if match else name
        seeds[name] = int(match.group(2)) if match else None
    for family in set(families.values()):
        runs = [name for name in names if families[name] == family]
        ids = [seeds[name] for name in runs]
        if len(ids) > 1 and (None in ids or len(set(ids)) != len(ids)):
            raise ValueError(f"Ambiguous or repeated seeds for {family}")
    frame["run"] = frame["model"]
    frame["model"] = frame["run"].map(families)
    expected = frame.groupby("model")["run"].nunique()
    metrics = [name for name in ["MAE", "RMSE", "WIS"] if name in frame]
    keys = [col for col in table if col not in metrics + ["n_forecasts", "n_wis"]]
    grouped = frame.groupby(keys, sort=False, dropna=False)
    counts = grouped["run"].nunique()
    if not counts.eq(counts.index.get_level_values("model").map(expected)).all():
        raise ValueError("Some comparison groups are missing a model run/seed")
    if grouped["n_forecasts"].nunique().gt(1).any():
        raise ValueError("Forecast counts differ across seeds")
    if "n_wis" in frame and grouped["n_wis"].nunique().gt(1).any():
        raise ValueError("Quantile availability differs across seeds")
    aggregations = {
        f"{metric}_{stat}": (metric, stat)
        for metric in metrics for stat in ["mean", "std"]
    }
    aggregations.update(n_runs=("run", "nunique"), n_forecasts_per_run=("n_forecasts", "first"))
    if "n_wis" in frame:
        aggregations["n_wis_per_run"] = ("n_wis", "first")
    result = grouped.agg(**aggregations).reset_index()
    ids_by_family = {
        family: ",".join(str(i) for i in sorted({seeds[name] for name in names
                                               if families[name] == family and seeds[name] is not None}))
        for family in set(families.values())
    }
    result["seed_ids"] = result["model"].map(ids_by_family)
    return result


def comparison_inputs(paths, refs=()):
    """Read local/fetched predictions with byte hashes and source commits.

    Identical local/Git copies of the same run are deduplicated; conflicting
    copies are rejected. Nested experiment folders have different targets and
    are deliberately not included in the 55-series comparison.
    """
    predictions, manifest, commits = {}, {}, {}

    def add(name, payload, source, commit):
        digest = hashlib.sha256(payload).hexdigest()
        if name in predictions:
            if digest != manifest[name]["sha256"]:
                raise ValueError(f"Conflicting prediction copies for {name}")
            manifest[name]["sources"].append({"path": source, "commit": commit})
            return
        predictions[name] = validate_predictions(pd.read_csv(BytesIO(payload)), source)
        manifest[name] = {"model": name, "sha256": digest,
                          "sources": [{"path": source, "commit": commit}]}

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for path in paths:
        path = Path(path)
        try:
            source = str(path.resolve().relative_to(ROOT))
        except ValueError:
            source = str(path)
        add(path.stem, path.read_bytes(), source, None)
    for ref in refs:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=ROOT, text=True
        ).strip()
        commits[ref] = commit
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", commit, "--", "results/predictions"],
            cwd=ROOT, text=True,
        ).splitlines()
        for filename in files:
            path = PurePosixPath(filename)
            if path.parent != PurePosixPath("results/predictions") or path.suffix != ".csv":
                continue
            payload = subprocess.check_output(["git", "show", f"{commit}:{filename}"], cwd=ROOT)
            add(path.stem, payload, filename, commit)
    return predictions, {"local_head": head, "references": commits, "inputs": list(manifest.values())}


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
    parser.add_argument("--comparison", action="store_true", help="Include seasons and mean/SD across seeds")
    parser.add_argument("--prediction-ref", action="append", default=[],
                        help="Also read predictions from a fetched Git branch/commit (repeatable)")
    args = parser.parse_args()
    paths = args.files or sorted(PRED_DIR.glob("*.csv"))
    try:
        if args.comparison:
            predictions, manifest = comparison_inputs(paths, args.prediction_ref)
            tables = summarize(predictions, include_seasons=True)
            summaries = {name.replace("metrics", "summary", 1): summarize_seeds(table)
                         for name, table in tables.items()}
            tables.update(summaries)
            tables["overall"] = tables["summary"].query("horizon == 'all'").drop(columns="horizon")
        else:
            if args.prediction_ref:
                parser.error("--prediction-ref requires --comparison")
            tables = evaluate_files(paths)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = args.output_dir / f"evaluation_{name}.csv"
        table.to_csv(path, index=False, float_format="%.8f")
        print(f"Saved {path}")
    if args.comparison:
        manifest.update(
            evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            season_assignment="target_epiweek; week 40 starts a season",
            aggregation="equal-weight run metrics; sample standard deviation (ddof=1)",
            wis="q10/q90 central 80% interval; q50 or y_pred median; no WIS for point-only runs",
        )
        (args.output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    overall = (tables["overall"] if args.comparison else
               tables["metrics"].query("horizon == 'all'").drop(columns="horizon"))
    print("\nOverall errors (ILI rate percentage points):")
    print(overall.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
