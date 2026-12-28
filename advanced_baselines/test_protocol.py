"""Independent checks of temporal boundaries and the uncertainty estimand.

Run with python -m unittest discover -s simulation -p test_protocol.py -v.
The checks complement test_experiments.py; no network access or model fitting.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
if (ROOT / '_deps').is_dir():
    sys.path.insert(0, str(ROOT / '_deps'))

import numpy as np
from run_experiments import Config, build_windows, paired_bootstrap, risk_candidates


class BoundaryAndSamplingTests(unittest.TestCase):
    @staticmethod
    def config():
        return Config(duration=10, W=2, H=1, tau_r=1, tau_g=1, delta=2)

    @staticmethod
    def row(window, pair):
        return int(np.flatnonzero(np.all(window['pairs'] == pair, axis=1))[0])

    def test_future_node_changes_labels_but_not_current_candidate_eligibility(self):
        past = np.array([[0, 1, .1], [1, 2, .2], [2, 0, .3]], float)
        future = np.array([[0, 2, 5.0], [0, 3, 5.0], [3, 1, 5.5]], float)
        old, _ = build_windows(past, self.config(), 7)
        new, audits = build_windows(np.concatenate([past, future]), self.config(), 7)
        old = next(w for w in old if w['T'] == 5)
        new = next(w for w in new if w['T'] == 5)
        np.testing.assert_array_equal(old['pairs'], new['pairs'])
        np.testing.assert_array_equal(old['X'], new['X'])
        np.testing.assert_array_equal(old['state'], new['state'])
        self.assertNotIn(3, new['pairs'])
        self.assertEqual(old['y'].sum(), 0)
        self.assertEqual(new['y'][self.row(new, [0, 2])], 1)
        audit = next(a for a in audits if a['T'] == 5)
        self.assertEqual(audit['outside_known_nodes'], 2)
        # An old edge outside [T-W,T) remains a repeated interaction.
        idx = self.row(new, [0, 1])
        self.assertEqual(new['state'][idx], 1)
        self.assertGreater(new['X'][idx, 11], 0)

    def test_cutoff_ties_stay_together_and_do_not_create_ordered_paths(self):
        events = np.array([[0, 1, .1], [1, 2, .2], [2, 0, .3],
                           [0, 2, 6.0], [0, 2, 6.0], [2, 1, 6.0]], float)
        windows, _ = build_windows(events, self.config(), 4)
        before = next(w for w in windows if w['T'] == 5)
        at = next(w for w in windows if w['T'] == 6)
        after = next(w for w in windows if w['T'] == 7)
        self.assertEqual(before['part'], 'train')
        self.assertEqual(at['part'], 'validation')
        self.assertEqual(before['y'][self.row(before, [0, 2])], 0)
        self.assertEqual(at['y'][self.row(at, [0, 2])], 1)
        self.assertEqual(at['y'][self.row(at, [2, 1])], 1)
        self.assertEqual(at['state'][self.row(at, [0, 2])], 0)
        self.assertEqual(after['state'][self.row(after, [0, 2])], 1)
        # Both steps occur at 6.0, so they are a static wedge but no strict path.
        wedge = self.row(after, [0, 1])
        self.assertGreater(after['X'][wedge, 0], 0)  # CN
        self.assertEqual(after['X'][wedge, 14], 0)  # observed temporal C

    def test_inverse_inclusion_weights_recover_each_negative_risk_set_size(self):
        nodes = np.arange(8)
        history = {(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (2, 3)}
        positive = {(0, 1), (0, 7), (1, 5), (3, 2)}
        pairs, pi = risk_candidates(nodes, history, positive, 42, 2, 1000)
        selected = {tuple(p) for p in pairs}
        self.assertTrue(positive <= selected)
        self.assertEqual(len(selected), len(pairs))
        for u in nodes:
            for state in (False, True):
                population = {(int(u), int(v)) for v in nodes if v != u
                              and (int(u), int(v)) not in positive
                              and (((int(u), int(v)) in history) == state)}
                estimate = sum(1 / probability for pair, probability in zip(pairs, pi)
                               if tuple(pair) in population)
                self.assertAlmostEqual(estimate, len(population), places=12)


def bootstrap_rows(seed_to_differences, state='first'):
    rows = []
    for seed, values in seed_to_differences.items():
        for t, difference in enumerate(values):
            baseline = .1 if np.isfinite(difference) else np.nan
            for model, value in [('A0', baseline), ('A4', baseline + difference)]:
                rows.append(dict(scenario='controlled', seed=seed, T=float(t),
                                 state=state, model=model, AP=value))
    return rows


class BootstrapScientificChecks(unittest.TestCase):
    def test_calendar_gaps_retained_and_networks_have_equal_weight(self):
        rows = bootstrap_rows({1: [0, np.nan, np.nan, .2], 2: [.8, .8, .8, .8]})
        result = paired_bootstrap(rows, Config(bootstrap=300, block_length=2))[0]
        self.assertEqual(result['calendar_windows_per_seed'], 4)
        self.assertEqual(result['paired_windows'], 6)
        # Equal independent-network means: ((0+.2)/2 + .8)/2 = .45.
        # Pooling all six valid windows incorrectly gives 3.4/6 instead.
        self.assertAlmostEqual(result['mean_AP_difference'], .45, places=12)
        self.assertTrue(np.isfinite(result['lower95']))
        self.assertTrue(np.isfinite(result['upper95']))

    def test_methods_are_paired_before_resampling(self):
        rows = []
        for t, baseline in enumerate([.1, .7, .2, .6, .1, .5]):
            for model, ap in [('A0', baseline), ('A4', baseline + .15)]:
                rows.append(dict(scenario='paired', seed=5, T=float(t),
                                 state='overall', model=model, AP=ap))
        result = paired_bootstrap(rows, Config(bootstrap=200, block_length=2))[0]
        self.assertAlmostEqual(result['mean_AP_difference'], .15, places=12)
        self.assertAlmostEqual(result['lower95'], .15, places=12)
        self.assertAlmostEqual(result['upper95'], .15, places=12)

    def test_duplicate_real_network_seeds_do_not_create_independent_time_samples(self):
        # Repeating the same observed network under different seed labels must
        # not shrink the uncertainty as though five new networks were observed.
        values = [0, 0, .8, .8]
        cfg = Config(bootstrap=1000, block_length=1)
        one = paired_bootstrap(bootstrap_rows({1: values}), cfg,
                               independent_sequences=False)[0]
        five = paired_bootstrap(bootstrap_rows({seed: values for seed in range(5)}),
                                cfg, independent_sequences=False)[0]
        self.assertAlmostEqual(one['mean_AP_difference'], five['mean_AP_difference'])
        self.assertAlmostEqual(one['lower95'], 0)
        self.assertAlmostEqual(five['lower95'], 0)
        self.assertAlmostEqual(one['upper95'], .8)
        self.assertAlmostEqual(five['upper95'], .8)
        self.assertIn('shared real-network time blocks', five['bootstrap_scope'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
