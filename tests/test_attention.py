"""Synthetic checks for attention direction, probability mass and seed summaries."""
from argparse import Namespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.attention_analysis import (AGES, FINAL_SETTINGS, age_attention, attention_totals,
    compare_lags, directional_attention, seed_summary, validate_attention, validate_settings)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.series = [f'{region}_{age}' for region in ['nat','hhs1'] for age in AGES]
        self.matrix = np.eye(10)
        self.matrix[4] = 0
        self.matrix[4,[0,4,5]] = [.6,.1,.3]
        self.matrix[0] = 0
        self.matrix[0,[0,4]] = [.8,.2]
        self.matrix[9] = 0
        self.matrix[9,[5,9]] = [.4,.6]
        self.matrix[5] = 0
        self.matrix[5,[5,9]] = [.9,.1]

    def test_direction_is_query_to_key_not_transposed(self):
        rows = directional_attention(self.matrix,self.series)
        part = rows[(rows.scope=='within_region')&(rows.young_age=='age0_4')].set_index('region')
        self.assertAlmostEqual(part.loc['nat','older_attends_younger'],.6)
        self.assertAlmostEqual(part.loc['nat','younger_attends_older'],.2)
        self.assertAlmostEqual(part.loc['nat','asymmetry'],.4)
        self.assertAlmostEqual(part.loc['all','older_attends_younger'],.5)
        self.assertAlmostEqual(part.loc['all','younger_attends_older'],.15)
        self.assertAlmostEqual(part.loc['all','asymmetry'],.35)

    def test_cross_region_keys_are_summed_without_changing_pair_definition(self):
        rows=directional_attention(self.matrix,self.series)
        row=rows[(rows.scope=='all_regions')&(rows.region=='nat')&(rows.young_age=='age0_4')].iloc[0]
        self.assertAlmostEqual(row.older_attends_younger,.9)
        self.assertAlmostEqual(row.younger_attends_older,.2)

    def test_age_heatmap_sums_key_mass_and_keeps_rows_normalized(self):
        result=age_attention(self.matrix,self.series)
        np.testing.assert_allclose(result.sum(axis=1),1)
        self.assertAlmostEqual(result[4,0],.65)
        self.assertAlmostEqual(result[0,4],.15)

    def test_short_batches_are_weighted_by_windows_and_patches(self):
        first=np.broadcast_to(np.eye(2),(1,2,3,2,2)).copy()
        second=np.broadcast_to(np.array([[0,1],[1,0]]),(1,1,3,2,2)).copy()
        a,n=attention_totals(first,[True,True])
        b,m=attention_totals(second,[True])
        result=(a+b)/(n+m)
        np.testing.assert_allclose(result[0],[[2/3,1/3],[1/3,2/3]])
        selected,count=attention_totals(first,[True,False])
        self.assertEqual(count,3)
        np.testing.assert_allclose(selected[0],3*np.eye(2))

    def test_invalid_probabilities_or_masks_are_rejected(self):
        for values in [np.ones((2,3)),np.full((2,2),np.nan),np.array([[1.1,-.1],[0,1]]),np.eye(2)*.9]:
            with self.subTest(values=values),self.assertRaises(ValueError):
                validate_attention(values)
        with self.assertRaises(ValueError):
            attention_totals(np.zeros((1,2,3,2,2)),[False,False])

    def test_seed_statistics_and_missing_seeds(self):
        rows=directional_attention(self.matrix,self.series).assign(seed=0,period='all',layer='all')
        other=rows.assign(seed=1,asymmetry=rows.asymmetry+.2)
        result=seed_summary(pd.concat([rows,other]))
        row=result[(result.region=='nat')&(result.scope=='within_region')&(result.young_age=='age0_4')].iloc[0]
        self.assertAlmostEqual(row.asymmetry_mean,.5)
        self.assertAlmostEqual(row.asymmetry_std,np.sqrt(.02))
        self.assertEqual(row.positive_seeds,2)
        with self.assertRaisesRegex(ValueError,'Missing seeds'):
            seed_summary(pd.concat([rows,other.iloc[1:]]))
        with self.assertRaisesRegex(ValueError,'Repeated seed'):
            seed_summary(pd.concat([rows,rows]))

    def test_checkpoint_settings_must_match_final_model(self):
        args=Namespace(**FINAL_SETTINGS,seed=0)
        validate_settings(args,0)
        args.head='series'
        with self.assertRaises(ValueError):
            validate_settings(args,0)

    def test_lag_join_uses_test_period_and_matching_age_region(self):
        rows=directional_attention(self.matrix,self.series).assign(seed=0,period='all',layer='all')
        summary=seed_summary(rows)
        regional=pd.DataFrame({'period':['test','test'],'region':['nat','hhs1'],
                               'age0_4':[1.,2.],'age5_24':[2.,1.]})
        overall=pd.DataFrame({'period':['test','test'],'age_group':['age0_4','age5_24'],
                              'n':[44,44],'median_lag':[1,1],'share_leads':[.75,.95],'pooled_lag':[1,1]})
        with patch('src.attention_analysis.reference_csv',side_effect=[regional,overall]):
            joined,pooled=compare_lags(summary,'unused')
        self.assertEqual(len(joined),4)
        self.assertEqual(pooled.set_index('young_age').loc['age5_24','share_leads'],.95)
        self.assertEqual(joined.set_index(['region','young_age']).loc[('hhs1','age0_4'),'median_lead_weeks'],2)


if __name__=='__main__':
    unittest.main()
