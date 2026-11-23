import contextlib
import io
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import basin_hydrology_model as model


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.old_dir = os.getcwd()
        os.chdir(self.temp_dir.name)
        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(os.chdir, self.old_dir)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_ten_year_projection_and_depletion_accounting(self):
        history = pd.DataFrame({'Year': [2040], 'Natural_Flow_TAF': [1000.0]})
        params = {'mu_log': np.log(1100.0), 'sigma_log': 0.3, 'phi_log': 0.4}
        depletion = model.build_out_of_state_depletions_table(2041, 10)
        pre, post = model.run_stochastic_projection(history, params, depletion, n_sims=500, seed=7)

        self.assertEqual(pre['Year'].tolist(), list(range(2041, 2051)))
        self.assertEqual(post['Year'].tolist(), list(range(2041, 2051)))
        self.assertEqual(depletion['Net_Depletion_Median_TAF'].iloc[0], 297.2)
        self.assertEqual(depletion['Net_Depletion_Median_TAF'].iloc[-1], 362.72)

        shocks = np.random.RandomState(7).normal(size=(500, 10))
        state = (np.log(1000.0) - params['mu_log']) / params['sigma_log']
        simulated_pre = np.empty((500, 10))
        simulated_post = np.empty((500, 10))
        for year in range(10):
            state = params['phi_log'] * state + np.sqrt(1 - params['phi_log']**2) * shocks[:, year]
            flows = np.exp(params['mu_log'] + params['sigma_log'] * state)
            q25, q75 = np.percentile(flows, [25, 75])
            deductions = np.where(
                flows <= q25, depletion['Net_Depletion_Dry_TAF'].iloc[year],
                np.where(flows >= q75, depletion['Net_Depletion_Wet_TAF'].iloc[year],
                         depletion['Net_Depletion_Median_TAF'].iloc[year])
            )
            simulated_pre[:, year] = flows
            simulated_post[:, year] = np.maximum(0, flows - deductions)

        for actual, expected in ((pre, simulated_pre), (post, simulated_post)):
            for column, percentile in (
                ('Dry_P10_TAF', 10), ('Dry_P25_TAF', 25), ('Median_P50_TAF', 50),
                ('Wet_P75_TAF', 75), ('Wet_P90_TAF', 90)
            ):
                np.testing.assert_array_equal(
                    actual[column].values, np.round(np.percentile(expected, percentile, axis=0), 2)
                )
            np.testing.assert_array_equal(actual['Mean_TAF'].values, np.round(expected.mean(axis=0), 2))
        self.assertTrue((post.iloc[:, 1:] >= 0).all().all())
        saved = pd.read_csv('ten_year_projection_summary.csv')
        self.assertEqual(saved['Year'].tolist(), list(range(2041, 2051)))
        self.assertEqual(saved.shape, (10, 13))
        model.plot_pre_and_post_depletion_projections(history, pre, post)
        self.assertTrue(os.path.isfile('fig3_pre_vs_post_depletions_10yr.png'))

    def test_rejects_misaligned_or_empty_schedule(self):
        history = pd.DataFrame({'Year': [2025], 'Natural_Flow_TAF': [1000.0]})
        params = {'mu_log': np.log(1000.0), 'sigma_log': 0.3, 'phi_log': 0.4}
        depletion = model.build_out_of_state_depletions_table(2026, 10)
        for schedule in (depletion.iloc[0:0], depletion.iloc[1:], depletion.iloc[::-1]):
            with self.subTest(years=schedule['Year'].tolist()):
                with self.assertRaises(ValueError):
                    model.run_stochastic_projection(history, params, schedule)

    def test_legacy_five_year_interface(self):
        history = model.generate_synthetic_basin_data()
        ts_stats = model.analyze_time_series_trend(history)
        params = model.fit_distributions_and_basin_params(history, ts_stats)
        depletion = model.build_out_of_state_depletions_table(2026, 5)
        pre, post = model.run_5yr_stochastic_projection(history, params, depletion)
        self.assertEqual(pre['Year'].tolist(), list(range(2026, 2031)))
        self.assertEqual(post['Year'].tolist(), list(range(2026, 2031)))
        self.assertEqual(pre['Median_P50_TAF'].iloc[0], 1067.3)
        self.assertEqual(post['Median_P50_TAF'].iloc[-1], 719.32)
        saved = pd.read_csv('five_year_projection_summary.csv')
        self.assertEqual(saved['Year'].tolist(), list(range(2026, 2031)))


if __name__ == '__main__':
    unittest.main()
