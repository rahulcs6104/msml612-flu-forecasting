"""Check target alignment and unmodified quantile bands in forecast examples."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluate import forecast_plot_data, plot_forecast_examples


class ForecastPlotTests(unittest.TestCase):
    def predictions(self):
        rows = []
        # Earlier observations exist before the first four-week forecast.
        for horizon, targets, values in [
            (1, [202241, 202244, 202245], [2., 3., 4.]),
            (4, [202244, 202245], [8., 10.]),
        ]:
            for target, predicted in zip(targets, values):
                rows.append({
                    'split': 'test', 'series': 'nat_age65plus', 'region': 'nat',
                    'age_group': 'age65plus', 'origin_epiweek': target-horizon,
                    'target_epiweek': target, 'horizon': horizon,
                    'y_true': {202241: 2., 202244: 9., 202245: 11.}[target],
                    'y_pred': predicted, 'q10': predicted-1, 'q90': predicted+1,
                })
        quantile = pd.DataFrame(rows)
        point = quantile.drop(columns=['q10', 'q90'])
        return {'transformer_quantile_s0': quantile,
                'patchtst_s0': point.assign(y_pred=point.y_pred+.3),
                'arima': point.assign(y_pred=point.y_pred+.2)}

    def test_horizon_target_alignment_and_exact_quantile_bounds(self):
        source = self.predictions()
        before = {name: frame.copy(deep=True) for name, frame in source.items()}
        data, truth = forecast_plot_data(source, 'nat_age65plus', '2022-23', 4)
        self.assertEqual(len(data), 6)
        self.assertTrue(data.horizon.eq(4).all())
        self.assertEqual(truth.target_epiweek.tolist(), [202241, 202244, 202245])
        quantile = data[data.model == 'transformer_quantile_s0']
        np.testing.assert_array_equal(quantile.forecast, [8., 10.])
        np.testing.assert_array_equal(quantile.q10, [7., 9.])
        np.testing.assert_array_equal(quantile.q90, [9., 11.])
        self.assertEqual(quantile.target_date.tolist(), [pd.Timestamp('2022-10-30'), pd.Timestamp('2022-11-06')])
        self.assertEqual(set(quantile.origin_epiweek), {202240, 202241})
        for name in source:
            pd.testing.assert_frame_equal(source[name], before[name])

    def test_separate_median_column_is_used_for_transformer_curve(self):
        source = self.predictions()
        source['transformer_quantile_s0']['q50'] = source['transformer_quantile_s0'].y_pred + .25
        data, _ = forecast_plot_data(source, 'nat_age65plus', '2022-23', 4)
        quantile = data[data.model == 'transformer_quantile_s0']
        np.testing.assert_array_equal(quantile.forecast, [8.25, 10.25])

    def test_missing_models_or_mismatched_coverage_are_rejected(self):
        source = self.predictions()
        with self.assertRaisesRegex(ValueError, 'Missing plot models'):
            forecast_plot_data({'arima': source['arima']}, 'nat_age65plus', '2022-23', 4)
        source['arima'] = source['arima'].iloc[:-1]
        with self.assertRaisesRegex(ValueError, 'coverage differs'):
            forecast_plot_data(source, 'nat_age65plus', '2022-23', 4)

    def test_absent_quantiles_and_inconsistent_observations_are_rejected(self):
        source = self.predictions()
        source['transformer_quantile_s0'] = source['transformer_quantile_s0'].drop(columns=['q10', 'q90'])
        with self.assertRaisesRegex(ValueError, 'requires q10/q90'):
            forecast_plot_data(source, 'nat_age65plus', '2022-23', 4)
        source = self.predictions()
        source['transformer_quantile_s0'].loc[1, 'y_true'] = 12
        with self.assertRaisesRegex(ValueError, 'disagree between forecast horizons'):
            forecast_plot_data(source, 'nat_age65plus', '2022-23', 4)

    def test_invalid_horizon_and_missing_series_fail_clearly(self):
        for horizon, series in [(5, 'nat_age65plus'), (1, 'nat_age5_24')]:
            with self.subTest(horizon=horizon, series=series), self.assertRaises(ValueError):
                forecast_plot_data(self.predictions(), series, '2022-23', horizon)

    def test_plot_export_retains_both_horizons_and_observed_series(self):
        with tempfile.TemporaryDirectory() as folder:
            files, data, truth = plot_forecast_examples(
                self.predictions(), ['nat_age65plus'], '2022-23', [1, 4], 0, Path(folder)
            )
            self.assertEqual(len(files), 2)
            self.assertTrue(all(path.exists() for path in files))
            self.assertEqual(set(data.horizon), {1, 4})
            self.assertEqual(len(truth), 3)
            self.assertEqual(len(data), 15)


if __name__ == '__main__':
    unittest.main()
