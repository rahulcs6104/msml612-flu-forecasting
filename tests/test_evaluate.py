"""Evaluator checks. Run from the repo root: python -m unittest discover -s tests -v."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluate import evaluate_files, load_predictions, summarize

ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        rows = []
        examples = {
            "test": {"age0_4": [0, 2], "age65plus": [-4, 6]},
            "covid": {"age0_4": [-1, 1], "age65plus": [-3, 3]},
        }
        for split, ages in examples.items():
            origin = 202239 if split == "test" else 201939
            for age, errors in ages.items():
                for horizon, error in enumerate(errors, 1):
                    rows.append({
                        "split": split,
                        "origin_epiweek": origin,
                        "target_epiweek": origin + horizon,
                        "series": f"nat_{age}",
                        "region": "nat",
                        "age_group": age,
                        "horizon": horizon,
                        "y_true": 10.0,
                        "y_pred": 10.0 + error,
                    })
        self.frame = pd.DataFrame(rows)

    def write_csv(self, frame=None, name="example.csv"):
        path = self.directory / name
        (self.frame if frame is None else frame).to_csv(path, index=False)
        return path

    def test_hand_calculated_errors(self):
        # Errors [0, 2]: MAE = 1, RMSE = sqrt(2), not mean([0, 2]).
        example = self.frame.query("split == 'test' and age_group == 'age0_4'")
        tables = evaluate_files([self.write_csv(example)])
        overall = tables["metrics"].query("horizon == 'all'").iloc[0]
        self.assertEqual(overall.MAE, 1.0)
        self.assertAlmostEqual(overall.RMSE, np.sqrt(2))
        self.assertEqual(overall.n_forecasts, 2)

    def test_split_age_and_horizon_grouping(self):
        tables = evaluate_files([self.write_csv()])
        metrics = tables["metrics"].set_index(["split", "horizon"])
        # Test errors [0, 2, -4, 6] pool to MAE 3 and RMSE sqrt(14).
        expected = {
            ("test", "all"): (3, np.sqrt(14), 4),
            ("test", 1): (2, np.sqrt(8), 2),
            ("test", 2): (4, np.sqrt(20), 2),
            ("covid", "all"): (2, np.sqrt(5), 4),
            ("covid", 1): (2, np.sqrt(5), 2),
            ("covid", 2): (2, np.sqrt(5), 2),
        }
        self.assertEqual(len(metrics), len(expected))
        for key, (mae, rmse, count) in expected.items():
            with self.subTest(group=key):
                row = metrics.loc[key]
                self.assertAlmostEqual(row.MAE, mae)
                self.assertAlmostEqual(row.RMSE, rmse)
                self.assertEqual(row.n_forecasts, count)
        by_age = tables["metrics_by_age"].set_index(["split", "age_group"])
        self.assertEqual(len(by_age), 4)
        for key, mae, rmse in [
            (("test", "age0_4"), 1, np.sqrt(2)),
            (("test", "age65plus"), 5, np.sqrt(26)),
            (("covid", "age0_4"), 1, 1),
            (("covid", "age65plus"), 3, 3),
        ]:
            self.assertAlmostEqual(by_age.loc[key].MAE, mae)
            self.assertAlmostEqual(by_age.loc[key].RMSE, rmse)
            self.assertEqual(by_age.loc[key].n_forecasts, 2)
        detail = tables["metrics_by_age_horizon"].set_index(
            ["split", "age_group", "horizon"]
        )
        self.assertEqual(len(detail), len(self.frame))
        for row in self.frame.itertuples():
            actual = detail.loc[(row.split, row.age_group, row.horizon)]
            error = abs(row.y_pred - row.y_true)
            self.assertEqual(actual.MAE, error)
            self.assertEqual(actual.RMSE, error)
            self.assertEqual(actual.n_forecasts, 1)

    def test_perfect_predictions_and_separate_models(self):
        perfect = self.frame.assign(y_pred=self.frame.y_true)
        tables = evaluate_files([
            self.write_csv(name="baseline.csv"),
            self.write_csv(perfect, "perfect.csv"),
        ])
        for table in tables.values():
            self.assertEqual(set(table.model), {"baseline", "perfect"})
            self.assertTrue(table.query("model == 'perfect'")[["MAE", "RMSE"]].eq(0).all().all())
        baseline = tables["metrics"].query("model == 'baseline' and split == 'test' and horizon == 'all'")
        self.assertEqual(baseline.iloc[0].MAE, 3)

    def test_rows_are_weighted_equally(self):
        # One zero-error row and two error-2 rows: pooled MAE is 4/3,
        # rather than the equally weighted group mean (0 + 2)/2 = 1.
        rows = self.frame.iloc[[0, 2, 3]].copy()
        rows["y_pred"] = [10, 12, 12]
        tables = evaluate_files([self.write_csv(rows)])
        row = tables["metrics"].query("horizon == 'all'").iloc[0]
        self.assertAlmostEqual(row.MAE, 4 / 3)
        self.assertAlmostEqual(row.RMSE, np.sqrt(8 / 3))
        self.assertEqual(row.n_forecasts, 3)

    def test_negative_predictions_are_scored_without_clipping(self):
        row = self.frame.iloc[:1].assign(y_true=1.0, y_pred=-1.0)
        result = evaluate_files([self.write_csv(row)])["metrics"]
        self.assertTrue(result.MAE.eq(2).all())
        self.assertTrue(result.RMSE.eq(2).all())

    def test_rejects_invalid_prediction_files(self):
        cases = {
            "missing column": self.frame.drop(columns="y_pred"),
            "empty file": self.frame.iloc[:0],
            "missing prediction": self.frame.assign(y_pred=np.nan),
            "missing truth": self.frame.assign(y_true=np.nan),
            "infinite prediction": self.frame.assign(y_pred=np.inf),
            "infinite truth": self.frame.assign(y_true=-np.inf),
            "non-numeric prediction": self.frame.assign(y_pred="bad"),
            "duplicate forecast": pd.concat([self.frame, self.frame.iloc[:1]]),
            "horizon zero": self.frame.assign(horizon=0),
            "horizon five": self.frame.assign(horizon=5),
            "fractional horizon": self.frame.assign(horizon=1.5),
            "fractional epiweek": self.frame.assign(origin_epiweek=202239.5),
            "target before origin": self.frame.assign(target_epiweek=200901),
            "target equals origin": self.frame.assign(target_epiweek=self.frame.origin_epiweek),
            "inconsistent series": self.frame.assign(series="nat_age5_24"),
            "blank split": self.frame.assign(split=" "),
        }
        for name, frame in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                load_predictions(self.write_csv(frame))

    def test_comparison_is_independent_of_row_order(self):
        original = load_predictions(self.write_csv())
        shuffled = original.sample(frac=1, random_state=0)
        tables = summarize({"original": original, "shuffled": shuffled})
        for table in tables.values():
            a = table.query("model == 'original'").drop(columns="model").reset_index(drop=True)
            b = table.query("model == 'shuffled'").drop(columns="model").reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b)

    def test_rejects_different_coverage_and_truth(self):
        frame = load_predictions(self.write_csv())
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            summarize({"full": frame, "incomplete": frame.iloc[1:]})
        with self.assertRaisesRegex(ValueError, "y_true differs"):
            summarize({"original": frame, "changed": frame.assign(y_true=11.0)})
        # Small differences from float32 inverse scaling are acceptable.
        rounded = frame.assign(y_true=frame.y_true.astype("float32") + 1e-6)
        summarize({"original": frame, "rounded": rounded})

    def test_optional_quantiles_do_not_change_point_scores(self):
        a = evaluate_files([self.write_csv()])
        b = evaluate_files([self.write_csv(self.frame.assign(q10=0, q90=20))])
        for name in a:
            pd.testing.assert_frame_equal(a[name], b[name].drop(columns=["WIS", "n_wis"]))

    def test_rejects_empty_input_and_duplicate_model_names(self):
        with self.assertRaisesRegex(ValueError, "No prediction"):
            evaluate_files([])
        path = self.write_csv()
        with self.assertRaisesRegex(ValueError, "Repeated model name"):
            evaluate_files([path, path])

    def test_matches_committed_results(self):
        paths = [ROOT / "results" / "predictions" / f"{model}.csv" for model in
                 ["naive", "seasonal_naive", "arima", "transformer_v1"]]
        tables = evaluate_files(paths)
        for name, actual in tables.items():
            expected = pd.read_csv(ROOT / "results" / "tables" / f"evaluation_{name}.csv")
            actual = actual.copy()
            keys = [c for c in actual.columns if c not in ["MAE", "RMSE", "n_forecasts"]]
            for key in keys:
                actual[key] = actual[key].astype(str)
                expected[key] = expected[key].astype(str)
            actual = actual.set_index(keys).sort_index()
            expected = expected.set_index(keys).sort_index()
            pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-8, rtol=1e-6)

    def test_command_line_writes_tables_to_requested_directory(self):
        source = self.write_csv()
        output = self.directory / "tables"
        result = subprocess.run(
            [sys.executable, "-m", "src.evaluate", str(source), "--output-dir", str(output)],
            cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, expected in evaluate_files([source]).items():
            actual = pd.read_csv(output / f"evaluation_{name}.csv")
            if "horizon" in actual:
                actual["horizon"] = actual.horizon.astype(str)
                expected = expected.assign(horizon=expected.horizon.astype(str))
            pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-8, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
