"""Season boundaries, seed aggregation and reproducible Git-source checks."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluate import (
    ROOT, comparison_inputs, forecast_seasons, summarize, summarize_seeds,
)


class ComparisonTests(unittest.TestCase):
    def predictions(self):
        return pd.DataFrame({
            'split': ['test', 'test'],
            'origin_epiweek': [202239, 202339],
            'target_epiweek': [202240, 202340],
            'series': ['nat_age65plus'] * 2, 'region': ['nat'] * 2,
            'age_group': ['age65plus'] * 2, 'horizon': [1, 1],
            'y_true': [2., 2.], 'y_pred': [3., 5.],
        })

    def test_seasons_use_target_week_40_boundary_and_53_week_year(self):
        weeks = pd.Series([202239, 202240, 202252, 202301, 202339, 202340, 202053, 202101])
        self.assertEqual(forecast_seasons(weeks).tolist(), [
            '2021-22', '2022-23', '2022-23', '2022-23',
            '2022-23', '2023-24', '2020-21', '2020-21',
        ])

    def test_target_season_grouping_and_pooled_scores(self):
        tables = summarize({'example': self.predictions()}, include_seasons=True)
        season = tables['metrics_by_season'].set_index('season')
        self.assertEqual(season.loc['2022-23'].MAE, 1.)
        self.assertEqual(season.loc['2023-24'].MAE, 3.)
        self.assertTrue(season.n_forecasts.eq(1).all())
        overall = tables['metrics'].query("horizon == 'all'").iloc[0]
        self.assertEqual(overall.MAE, 2.)
        self.assertAlmostEqual(overall.RMSE, np.sqrt(5))
        detailed = tables['metrics_by_season_horizon']
        self.assertEqual(len(detailed), 2)
        self.assertTrue(detailed.horizon.eq(1).all())

    def test_seed_mean_and_sample_sd_are_not_pooled_rmse(self):
        table = pd.DataFrame({
            'split': ['test'] * 3, 'model': ['testmodel_s0', 'testmodel_s1', 'naive'],
            'horizon': ['all'] * 3, 'MAE': [1., 3., 5.],
            'RMSE': [2., 6., 7.], 'n_forecasts': [4, 4, 4],
            'WIS': [.2, .4, np.nan], 'n_wis': [4, 4, 0],
        })
        result = summarize_seeds(table).set_index('model')
        row = result.loc['testmodel']
        self.assertEqual(row.MAE_mean, 2.)
        self.assertAlmostEqual(row.MAE_std, np.sqrt(2))
        self.assertEqual(row.RMSE_mean, 4.)
        self.assertAlmostEqual(row.RMSE_std, np.sqrt(8))
        self.assertAlmostEqual(row.WIS_mean, .3)
        self.assertEqual(row.n_runs, 2)
        self.assertEqual(row.seed_ids, '0,1')
        self.assertEqual(row.n_forecasts_per_run, 4)
        baseline = result.loc['naive']
        self.assertEqual(baseline.n_runs, 1)
        self.assertEqual(baseline.seed_ids, '')
        self.assertTrue(pd.isna(baseline.MAE_std))
        self.assertTrue(pd.isna(baseline.WIS_mean))
        self.assertEqual(baseline.n_wis_per_run, 0)

    def test_single_seed_has_undefined_spread(self):
        table = pd.DataFrame({'split': ['test'], 'model': ['example_s0'],
                              'MAE': [1.], 'RMSE': [2.], 'n_forecasts': [4]})
        result = summarize_seeds(table).iloc[0]
        self.assertEqual(result.seed_ids, '0')
        self.assertTrue(pd.isna(result.MAE_std))

    def test_missing_seed_in_one_split_is_rejected(self):
        table = pd.DataFrame({
            'split': ['test', 'test', 'covid'],
            'model': ['example_s0', 'example_s1', 'example_s0'],
            'MAE': [1.] * 3, 'RMSE': [2.] * 3, 'n_forecasts': [4] * 3,
        })
        with self.assertRaisesRegex(ValueError, 'missing a model run'):
            summarize_seeds(table)

    def test_ambiguous_names_and_inconsistent_counts_are_rejected(self):
        base = pd.DataFrame({'split': ['test'] * 2,
                              'model': ['example_s0', 'example_s1'],
                              'MAE': [1.] * 2, 'RMSE': [2.] * 2, 'n_forecasts': [4] * 2})
        cases = [
            base.assign(model=['example', 'example_s0']),
            base.assign(model=['example_s0', 'example_s00']),
            base.assign(n_forecasts=[4, 3]),
            base.assign(WIS=[.2, np.nan], n_wis=[4, 0]),
        ]
        for table in cases:
            with self.subTest(models=table.model.tolist()), self.assertRaises(ValueError):
                summarize_seeds(table)

    def test_identical_local_and_git_files_are_deduplicated(self):
        path = ROOT / 'results/predictions/naive.csv'
        predictions, manifest = comparison_inputs([path], ['HEAD'])
        self.assertIn('naive', predictions)
        source = next(row for row in manifest['inputs'] if row['model'] == 'naive')
        self.assertEqual(len(source['sources']), 2)
        self.assertEqual(len(source['sha256']), 64)
        self.assertEqual(source['sources'][1]['commit'], manifest['references']['HEAD'])
        # Totals/Q2 forecasts belong in a separate comparison with matching targets.
        self.assertNotIn('arima_totals', predictions)

    def test_conflicting_local_and_git_copies_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'naive.csv'
            self.predictions().to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Conflicting prediction copies'):
                comparison_inputs([path], ['HEAD'])

    def test_comparison_cli_outputs_seasons_seed_summary_and_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            files = []
            for seed in [0, 1]:
                path = directory / f'example_s{seed}.csv'
                frame = self.predictions()
                frame['y_pred'] += seed * 2
                frame.to_csv(path, index=False)
                files.append(str(path))
            output = directory / 'tables'
            result = subprocess.run(
                [sys.executable, '-m', 'src.evaluate', *files, '--comparison',
                 '--output-dir', str(output)], cwd=ROOT, capture_output=True, text=True,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            table = pd.read_csv(output / 'evaluation_overall.csv')
            row = table.iloc[0]
            self.assertEqual(row.model, 'example')
            self.assertEqual(row.n_runs, 2)
            self.assertEqual(row.MAE_mean, 3.)
            self.assertAlmostEqual(row.MAE_std, np.sqrt(2))
            seasons = pd.read_csv(output / 'evaluation_summary_by_season.csv')
            self.assertEqual(set(seasons.season), {'2022-23', '2023-24'})
            self.assertTrue((output / 'evaluation_manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
