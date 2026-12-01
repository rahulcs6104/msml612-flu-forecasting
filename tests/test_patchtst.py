"""Checks for independent channels, training splits and prediction alignment."""
from argparse import Namespace
import unittest

import numpy as np
import pandas as pd
import torch
from transformers import PatchTSTForPrediction

from src.data import load_processed, train_frame
from src.patchtst_baseline import make_config, prediction_rows, prepare_data, set_seed


class PatchTSTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.args = Namespace(L=12, patch_length=4, patch_stride=4,
                              d_model=16, layers=1, dropout=0.0)

    def test_other_channels_cannot_change_a_series_forecast(self):
        set_seed(0)
        config = make_config(self.args, 3)
        self.assertFalse(config.channel_attention)
        self.assertTrue(config.share_embedding)
        self.assertTrue(config.share_projection)
        model = PatchTSTForPrediction(config).eval()
        x = torch.randn(2, 12, 3)
        changed = x.clone()
        changed[:, :, 1:] = 100 * torch.randn(2, 12, 2)
        with torch.no_grad():
            before = model(past_values=x).prediction_outputs
            after = model(past_values=changed).prediction_outputs
        self.assertEqual(before.shape, (2, 4, 3))
        torch.testing.assert_close(before[:, :, 0], after[:, :, 0], atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(before[:, :, 1:], after[:, :, 1:]))

    def test_same_seed_reproduces_initial_predictions(self):
        x = torch.ones(2, 12, 2)
        outputs = []
        for _ in range(2):
            set_seed(1)
            model = PatchTSTForPrediction(make_config(self.args, 2)).eval()
            with torch.no_grad():
                outputs.append(model(past_values=x).prediction_outputs)
        torch.testing.assert_close(*outputs, rtol=0, atol=0)

    def test_training_scaler_and_windows_do_not_use_future_targets(self):
        df = load_processed()
        scaler, data = prepare_data(df, 52)
        expected = np.log1p(train_frame(df).to_numpy())
        np.testing.assert_allclose(scaler.mean, expected.mean(axis=0))
        np.testing.assert_allclose(scaler.std, expected.std(axis=0))
        altered = df.copy()
        altered.loc[201840:] *= 100
        changed_scaler, changed_data = prepare_data(altered, 52)
        np.testing.assert_array_equal(scaler.mean, changed_scaler.mean)
        torch.testing.assert_close(data['train'][0], changed_data['train'][0])
        torch.testing.assert_close(data['train'][1], changed_data['train'][1])
        self.assertEqual({s: len(v[0]) for s, v in data.items()},
                         {'train': 414, 'val': 49, 'test': 206, 'covid': 154})

    def test_prediction_rows_align_origins_horizons_and_series(self):
        df = pd.DataFrame(np.arange(16).reshape(8, 2), index=np.arange(202240, 202248),
                          columns=['nat_age0_4', 'nat_age65plus'])
        origins = np.array([202240, 202242])
        predictions = np.arange(16).reshape(2, 4, 2) / 10
        rows = prediction_rows(df, 'test', origins, predictions)
        self.assertEqual(len(rows), 16)
        for row in rows.itertuples():
            origin_index = list(origins).index(row.origin_epiweek)
            series_index = list(df.columns).index(row.series)
            self.assertEqual(row.target_epiweek, row.origin_epiweek + row.horizon)
            self.assertEqual(row.y_true, df.loc[row.target_epiweek, row.series])
            self.assertEqual(row.y_pred, predictions[origin_index, row.horizon - 1, series_index])

    def test_incomplete_patch_layout_is_rejected(self):
        self.args.L = 13
        with self.assertRaises(ValueError):
            make_config(self.args, 2)


if __name__ == '__main__':
    unittest.main()
