"""Hand-calculated and integration checks for the central-80%-interval WIS."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluate import evaluate_files, load_predictions, weighted_interval_score

ROOT = Path(__file__).resolve().parents[1]


class WisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        rows = []
        for split, origin in [("test", 202239), ("covid", 201939)]:
            for index, truth in enumerate([5, 1, 9, 3]):
                age = "age0_4" if index < 2 else "age65plus"
                horizon = index % 2 + 1
                rows.append({
                    "split": split, "origin_epiweek": origin,
                    "target_epiweek": origin + horizon,
                    "series": f"nat_{age}", "region": "nat", "age_group": age,
                    "horizon": horizon, "y_true": truth, "y_pred": 6.0,
                    "q10": 3.0, "q50": 5.0, "q90": 7.0,
                })
        self.frame = pd.DataFrame(rows)

    def write_csv(self, frame=None, name="quantile.csv"):
        path = self.directory / name
        (self.frame if frame is None else frame).to_csv(path, index=False)
        return path

    def test_hand_calculated_inside_outside_and_boundary_scores(self):
        # [3, 7], median 5: interval score is 4 inside and 24 at y=1/9.
        # At y=3/7, the median absolute error is 2 and the interval score 4.
        actual = weighted_interval_score(
            np.array([5, 1, 9, 3, 7]), np.full(5, 5), np.full(5, 3), np.full(5, 7)
        )
        np.testing.assert_allclose(actual, np.array([4, 44, 44, 14, 14]) / 15)

    def test_degenerate_interval_reduces_to_absolute_error(self):
        y = np.array([3, 5, 7])
        point = np.full(3, 5)
        np.testing.assert_allclose(weighted_interval_score(y, point, point, point), [2, 0, 2])

    def test_matches_twice_mean_pinball_loss(self):
        # Independent definition: WIS is the mean of three quantile scores.
        rng = np.random.default_rng(0)
        quantiles = np.sort(rng.normal(size=(40, 3)), axis=1)
        y = rng.normal(size=40)
        error = y[:, None] - quantiles
        levels = np.array([0.1, 0.5, 0.9])
        expected = 2 * np.maximum(levels * error, (levels - 1) * error).mean(axis=1)
        actual = weighted_interval_score(y, quantiles[:, 1], quantiles[:, 0], quantiles[:, 2])
        np.testing.assert_allclose(actual, expected)

    def test_grouped_scores_and_forecast_counts(self):
        tables = evaluate_files([self.write_csv()])
        metrics = tables["metrics"].set_index(["split", "horizon"])
        for split in ["test", "covid"]:
            for horizon, expected, count in [("all", 53 / 30, 4), (1, 8 / 5, 2), (2, 29 / 15, 2)]:
                row = metrics.loc[(split, horizon)]
                self.assertAlmostEqual(row.WIS, expected)
                self.assertEqual(row.n_wis, count)
                self.assertEqual(row.n_forecasts, count)
        age = tables["metrics_by_age"].set_index(["split", "age_group"])
        self.assertAlmostEqual(age.loc[("test", "age0_4")].WIS, 8 / 5)
        self.assertAlmostEqual(age.loc[("test", "age65plus")].WIS, 29 / 15)
        detail = tables["metrics_by_age_horizon"]
        self.assertEqual(len(detail), 8)
        expected_rows = [4 / 15, 44 / 15, 44 / 15, 14 / 15] * 2
        for source, expected in zip(self.frame.itertuples(), expected_rows):
            row = detail[(detail.split == source.split) & (detail.age_group == source.age_group)
                         & (detail.horizon == source.horizon)].iloc[0]
            self.assertAlmostEqual(row.WIS, expected)
            self.assertEqual(row.n_wis, 1)

    def test_explicit_median_and_shared_format_fallback(self):
        explicit = evaluate_files([self.write_csv()])
        fallback = self.frame.drop(columns="q50").assign(y_pred=5.0)
        implicit = evaluate_files([self.write_csv(fallback)])
        for name in explicit:
            np.testing.assert_allclose(explicit[name].WIS, implicit[name].WIS)
        # Point errors use y_pred=6, whereas WIS uses the separate median=5.
        row = explicit["metrics"].query("split == 'test' and horizon == 'all'").iloc[0]
        self.assertEqual(row.MAE, 3)
        self.assertAlmostEqual(row.WIS, 53 / 30)

    def test_point_models_have_no_fabricated_wis(self):
        point = self.frame.drop(columns=["q10", "q50", "q90"])
        point_tables = evaluate_files([self.write_csv(point, "point.csv")])
        mixed = evaluate_files([
            self.directory / "point.csv", self.write_csv(),
        ])
        for name, table in mixed.items():
            rows = table.query("model == 'point'").reset_index(drop=True)
            self.assertTrue(rows.WIS.isna().all())
            self.assertTrue(rows.n_wis.eq(0).all())
            pd.testing.assert_frame_equal(rows.drop(columns=["WIS", "n_wis"]), point_tables[name])

    def test_rejects_partial_missing_and_crossed_quantiles(self):
        cases = {
            "no upper bound": self.frame.drop(columns="q90"),
            "no lower bound": self.frame.drop(columns="q10"),
            "median only": self.frame.drop(columns=["q10", "q90"]),
            "missing bound": self.frame.assign(q10=np.nan),
            "one missing bound": self.frame.assign(q90=[np.nan] + [7.] * 7),
            "infinite bound": self.frame.assign(q90=np.inf),
            "missing median": self.frame.assign(q50=np.nan),
            "non-numeric median": self.frame.assign(q50="bad"),
            "crossed bounds": self.frame.assign(q10=8),
            "median below interval": self.frame.assign(q50=2),
            "median above interval": self.frame.assign(q50=8),
            "invalid fallback median": self.frame.drop(columns="q50").assign(y_pred=8),
        }
        for name, frame in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                load_predictions(self.write_csv(frame))

    def test_direct_function_validates_shape_finiteness_and_order(self):
        for inputs in [([5, 6], [5], [3, 3], [7, 7]),
                       ([np.nan], [5], [3], [7]),
                       ([5], [2], [3], [7])]:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                weighted_interval_score(*inputs)

    def test_cli_saves_wis_and_blank_values_for_point_models(self):
        quantile = self.write_csv()
        point = self.write_csv(self.frame.drop(columns=["q10", "q50", "q90"]), "point.csv")
        output = self.directory / "tables"
        result = subprocess.run(
            [sys.executable, "-m", "src.evaluate", str(quantile), str(point), "--output-dir", str(output)],
            cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = evaluate_files([quantile, point])
        for name, table in expected.items():
            saved = pd.read_csv(output / f"evaluation_{name}.csv")
            if "horizon" in table:
                saved["horizon"] = saved.horizon.astype(str)
                table = table.assign(horizon=table.horizon.astype(str))
            pd.testing.assert_frame_equal(saved, table, check_exact=False, atol=1e-8, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
