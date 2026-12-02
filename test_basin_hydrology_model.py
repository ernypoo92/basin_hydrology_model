import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch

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

    def test_projection_through_2050(self):
        history = pd.DataFrame({'Year': [2024], 'Natural_Flow_TAF': [1000.0]})
        params = {'mu_log': np.log(1100.0), 'sigma_log': 0.3, 'phi_log': 0.4}
        depletion = model.build_out_of_state_depletions_table(2025, 26)
        pre, post = model.run_2050_stochastic_projection(
            history, params, depletion, n_sims=500, seed=7
        )
        self.assertEqual(pre['Year'].tolist(), list(range(2025, 2051)))
        self.assertEqual(post['Year'].tolist(), list(range(2025, 2051)))
        saved = pd.read_csv('projection_summary_through_2050.csv')
        self.assertEqual(saved['Year'].tolist(), list(range(2025, 2051)))
        self.assertEqual(saved.shape, (26, 13))

    def test_chart_titles_do_not_include_step_numbers(self):
        history = model.generate_synthetic_basin_data()
        stats = model.analyze_time_series_trend(history)
        params = model.fit_distributions_and_basin_params(history, stats)
        depletion = model.build_out_of_state_depletions_table(2026, 5)
        pre, post = model.run_5yr_stochastic_projection(history, params, depletion, n_sims=100)
        titles = []

        def capture_titles(*args, **kwargs):
            fig = model.plt.gcf()
            if fig._suptitle is not None:
                titles.append(fig._suptitle.get_text())
            titles.extend(ax.get_title() for ax in fig.axes)

        with patch.object(model.plt, 'savefig', side_effect=capture_titles):
            model.plot_time_series_trend(history, stats)
            model.plot_distribution_comparison(history, params)
            model.plot_pre_and_post_depletion_projections(history, pre, post)

        self.assertTrue(titles)
        for title in titles:
            self.assertNotRegex(title, r'(?i)\bstep\s*\d+\s*:')

    def test_workbook_loading_and_history_driven_depletions(self):
        years = list(range(2001, 2009))
        totals_taf = [1000, 1100, 2000, 2100, 2200, 2300, 3000, 3100]
        # Uintah carries compact-cap excess (cap = 1369 TAF) only in the two wet years
        uintah_taf = [500, 500, 500, 500, 500, 500, 1869, 2069]

        yield_rows, budget_rows = [], []
        for yr, total, uintah in zip(years, totals_taf, uintah_taf):
            yield_rows.append({'Basin': 'Uintah', 'State': 'All', 'Variable': 'Yield',
                               'Year': yr, 'Value': uintah * 1000.0})
            yield_rows.append({'Basin': 'Bear River', 'State': 'All', 'Variable': 'Yield',
                               'Year': yr, 'Value': (total - uintah) * 1000.0})
            # Counted: Idaho + Wyoming Bear River depletions (100 TAF total)
            budget_rows.append({'Basin': 'Bear River', 'State': 'Idaho',
                                'Variable': 'Agriculture Depletions', 'Year': yr, 'Value': 60000.0})
            budget_rows.append({'Basin': 'Bear River', 'State': 'Wyoming',
                                'Variable': 'M&I Depletions', 'Year': yr, 'Value': 40000.0})
            # Excluded: in-state depletions and non-depletion variables
            budget_rows.append({'Basin': 'Bear River', 'State': 'Utah',
                                'Variable': 'Agriculture Depletions', 'Year': yr, 'Value': 99999.0})
            budget_rows.append({'Basin': 'Bear River', 'State': 'Idaho',
                                'Variable': 'M&I Diversions', 'Year': yr, 'Value': 88888.0})

        with pd.ExcelWriter('Water Budget.xlsx') as writer:
            pd.DataFrame(budget_rows).to_excel(writer, sheet_name='Sheet1', index=False)
            pd.DataFrame(yield_rows).to_excel(writer, sheet_name='Yeilds', index=False)

        df_basin, oos_history = model.load_utah_water_budget_data('Water Budget.xlsx')
        self.assertEqual(df_basin['Year'].tolist(), years)
        np.testing.assert_allclose(df_basin['Natural_Flow_TAF'].values, totals_taf)
        np.testing.assert_allclose(oos_history['Bear_River_OOS_Depletion_TAF'].values, [100.0] * 8)
        np.testing.assert_allclose(oos_history['Compact_Cap_Excess_TAF'].values,
                                   [0, 0, 0, 0, 0, 0, 500, 700])

        schedule = model.build_depletions_table_from_history(df_basin, oos_history, 2009, 5)
        self.assertEqual(schedule['Year'].tolist(), list(range(2009, 2014)))
        # Dry (<= P25): years 2001-2002 -> 100 TAF; Wet (>= P75): 2007-2008 -> 100 + 600 TAF
        np.testing.assert_allclose(schedule['Net_Depletion_Dry_TAF'].values, [100.0] * 5)
        np.testing.assert_allclose(schedule['Net_Depletion_Median_TAF'].values, [100.0] * 5)
        np.testing.assert_allclose(schedule['Net_Depletion_Wet_TAF'].values, [700.0] * 5)

        params = {'mu_log': np.log(2000.0), 'sigma_log': 0.3, 'phi_log': 0.2}
        pre, post = model.run_stochastic_projection(df_basin, params, schedule, n_sims=500, seed=3)
        self.assertEqual(post['Year'].tolist(), list(range(2009, 2014)))
        self.assertTrue((post['Median_P50_TAF'] < pre['Median_P50_TAF']).all())


if __name__ == '__main__':
    unittest.main()
