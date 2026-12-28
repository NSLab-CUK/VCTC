"""Numerical proof checks: python -m unittest discover -s simulation -v."""
import unittest

import numpy as np

from vctc import (compute_features, conditional_moments, enumerated_moments,
                  kernel_matrix, kernel_statistics, moments_from_matrix)


class ConditionalVarianceTests(unittest.TestCase):
    def test_proposal_counterexample(self):
        s = np.arange(1, 5)
        t = s + 0.5
        K = (s[:, None] < t[None, :]).astype(float)
        mean, variance = moments_from_matrix(K, 2, 2)
        enum_mean, enum_variance, values = enumerated_moments(K, 2, 2)
        self.assertEqual(len(values), 36)
        self.assertAlmostEqual(mean, 2.5, places=13)
        self.assertAlmostEqual(variance, 35 / 36, places=13)
        self.assertAlmostEqual(enum_mean, mean, places=13)
        self.assertAlmostEqual(enum_variance, variance, places=13)
        self.assertEqual(K[np.ix_([0, 1], [2, 3])].sum(), 4.0)
        self.assertEqual(K[np.ix_([2, 3], [0, 1])].sum(), 0.0)

    def test_all_subset_sizes_and_shared_events(self):
        rng = np.random.default_rng(7201)
        for m, n in [(1, 1), (1, 4), (4, 1), (2, 3), (4, 4), (5, 3)]:
            K = rng.random((m, n))
            for a in range(m + 1):
                for b in range(n + 1):
                    actual = moments_from_matrix(K, a, b)
                    em, ev, _ = enumerated_moments(K, a, b)
                    np.testing.assert_allclose(actual, (em, ev), rtol=1e-12, atol=2e-13)

    def test_centered_and_second_moment_forms(self):
        rng = np.random.default_rng(14)
        for _ in range(80):
            m, n = rng.integers(2, 9, size=2)
            a, b = rng.integers(0, m + 1), rng.integers(0, n + 1)
            K = rng.random((m, n))
            S = K.sum()
            R2, C2, F = np.sum(K.sum(1)**2), np.sum(K.sum(0)**2), np.sum(K**2)
            p, q = a / m, b / n
            p2, q2 = a * (a - 1) / (m * (m - 1)), b * (b - 1) / (n * (n - 1))
            second = (p2*q2*S*S + (p-p2)*q2*R2 + p2*(q-q2)*C2
                      + (p-p2)*(q-q2)*F)
            mu, var = moments_from_matrix(K, a, b)
            self.assertAlmostEqual(var, second - mu*mu, delta=2e-11)

    def test_degenerate_and_empty_kernels(self):
        for shape in [(0, 0), (0, 3), (4, 0), (1, 1), (3, 5)]:
            for value in [0.0, 1.0, 0.37]:
                K = np.full(shape, value)
                m, n = shape
                for a, b in [(0, 0), (m, n), (m // 2, n // 2)]:
                    mu, var = moments_from_matrix(K, a, b)
                    self.assertAlmostEqual(mu, a*b*value, places=12)
                    self.assertAlmostEqual(var, 0.0, places=12)

    def test_shrunken_reference_calibration(self):
        rng = np.random.default_rng(101)
        K = rng.random((4, 5))
        mu, var = moments_from_matrix(K, 2, 2)
        _, _, values = enumerated_moments(K, 2, 2)
        Q, kappa, eps = 4.0, 5.0, 1e-6
        Z = Q/(Q+kappa)*(values-mu)/np.sqrt(var+eps)
        self.assertAlmostEqual(float(Z.mean()), 0.0, places=13)
        self.assertAlmostEqual(float(Z.var()), (Q/(Q+kappa))**2*var/(var+eps), places=13)
        self.assertLessEqual(float(Z.var()), 1.0)

    def test_one_side_deterministic_does_not_kill_other_variance(self):
        for K, a, b in [(np.array([[0.1, 0.2, 0.7, 1.0]]), 1, 2),
                        (np.array([[0.1], [0.2], [0.7], [1.0]]), 2, 1),
                        (np.array([[0.1, 0.5, 0.7], [0.3, 0.9, 0.6]]), 2, 1)]:
            mean, var = moments_from_matrix(K, a, b)
            em, ev, _ = enumerated_moments(K, a, b)
            self.assertGreater(var, 0.0)
            np.testing.assert_allclose((mean, var), (em, ev), atol=1e-14)

    def test_small_kernel_variance_scale(self):
        K = np.array([[0.0, 0.2, 0.7], [0.3, 0.9, 0.6]])
        base_mean, base_var = moments_from_matrix(K, 1, 2)
        for scale in [1e-6, 1e-30, 1e-100]:
            mean, var = moments_from_matrix(scale*K, 1, 2)
            np.testing.assert_allclose(mean / scale, base_mean, rtol=1e-12)
            np.testing.assert_allclose(var / (scale*scale), base_var, rtol=1e-12)


class TimeScanTests(unittest.TestCase):
    def compare_stats(self, s, t, T, tau_r, tau_g, delta):
        scan = kernel_statistics(s, t, T, tau_r, tau_g, delta)
        brute = kernel_statistics(s, t, T, tau_r, tau_g, delta, method="brute")
        for name in ["S", "R2", "C2", "F"]:
            np.testing.assert_allclose(getattr(scan, name), getattr(brute, name),
                                       rtol=1e-10, atol=1e-11, err_msg=name)
        for a, b in [(0, 0), (len(s), len(t)), (len(s)//2, len(t)//2)]:
            np.testing.assert_allclose(conditional_moments(scan, a, b),
                                       conditional_moments(brute, a, b),
                                       rtol=1e-9, atol=1e-11)

    def test_randomized_scan_equivalence(self):
        rng = np.random.default_rng(381)
        for _ in range(160):
            s = rng.integers(0, 100, size=int(rng.integers(0, 70))).astype(float)/5
            t = rng.integers(0, 100, size=int(rng.integers(0, 70))).astype(float)/5
            self.compare_stats(s, t, 20, rng.uniform(0.1, 40),
                               rng.uniform(0.05, 10), rng.uniform(0.01, 30))

    def test_strict_ties_and_inclusive_max_gap(self):
        s, t = [1.0, 1.0, 2.0], [1.0, 2.0, 3.0]
        K = kernel_matrix(s, t, 4, 5, 3, 1)
        self.assertEqual(np.count_nonzero(K), 3)
        self.assertEqual(K[0, 0], 0.0)
        self.assertEqual(K[0, 2], 0.0)
        self.compare_stats(s, t, 4, 5, 3, 1)

    def test_large_epoch_and_extreme_decay(self):
        s = np.array([0.0, 0.125, 2.0, 100.0, 200.0])
        t = np.array([0.125, 0.25, 1.0, 4.0, 200.0, 201.0])
        for tau_g in [1e-4, 0.5, 1e8]:
            self.compare_stats(s+1e12, t+1e12, 1e12+202, 100, tau_g, 20)
            a = kernel_statistics(s, t, 202, 100, tau_g, 20)
            b = kernel_statistics(s+1e12, t+1e12, 1e12+202, 100, tau_g, 20)
            np.testing.assert_allclose([a.S, a.R2, a.C2, a.F], [b.S, b.R2, b.C2, b.F], atol=1e-13)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            kernel_statistics([1], [2], 2, 1, 1, 1)
        with self.assertRaises(ValueError):
            kernel_statistics([1], [2], 3, 0, 1, 1)
        with self.assertRaises(ValueError):
            moments_from_matrix(np.ones((2, 2)), 3, 1)
        with self.assertRaises(ValueError):
            compute_features([[0.5, 1, 1]], 2, 1, 1, 1, 1)


class EventGraphTests(unittest.TestCase):
    def compare_graphs(self, events, T=20.0, W=15.0, delta=3.0):
        options = dict(T=T, W=W, tau_r=7.0, tau_g=1.5, delta=delta)
        scan = compute_features(events, **options)
        brute = compute_features(events, method="brute", **options)
        self.assertEqual(scan.keys(), brute.keys())
        for pair in scan:
            for key in scan[pair]:
                np.testing.assert_allclose(scan[pair][key], brute[pair][key],
                                           rtol=1e-9, atol=5e-10, err_msg=f"{pair} {key}")

    def test_graph_scans_with_duplicate_events(self):
        rng = np.random.default_rng(100)
        for _ in range(25):
            events = np.column_stack([rng.integers(0, 9, 150), rng.integers(0, 9, 150),
                                       rng.integers(0, 40, 150)/2])
            self.compare_graphs(events)

    def test_history_filter_and_no_future_leakage(self):
        events = np.array([[0, 1, 5], [1, 2, 6], [0, 1, 19], [1, 2, 20],
                           [2, 3, 4], [3, 4, 6], [0, 0, 9]], dtype=float)
        base = compute_features(events, 20, 15, 7, 1.5, 3)
        truncated = compute_features(events[(events[:, 2] < 20) & (events[:, 2] >= 5)],
                                      20, 15, 7, 1.5, 3)
        self.assertEqual(base, truncated)
        self.assertNotIn((2, 4), base)
        self.assertIn((0, 2), base)
        self.assertNotIn((0, 0), base)

    def test_single_partner_and_zero_kernel(self):
        events = np.array([[0, 1, 1], [0, 1, 2], [1, 2, 3], [1, 2, 4]])
        row = compute_features(events, 5, 5, 2, 1, 4)[(0, 2)]
        self.assertEqual(row["V"], 0.0)
        self.assertEqual(row["Z"], 0.0)
        self.assertEqual(row["Q"], 4.0)
        zero = compute_features(events, 5, 5, 2, 1, 0.5)[(0, 2)]
        self.assertEqual(zero["C"], 0)
        self.assertEqual(zero["mu"], 0)
        self.assertEqual(zero["V"], 0)
        self.assertEqual(zero["Q"], 4.0)
        self.assertEqual(compute_features([], 5, 5, 2, 1, 4), {})


if __name__ == "__main__":
    import sys
    if "--json" not in sys.argv:
        unittest.main(verbosity=2)
    else:
        import argparse
        import json
        import platform
        import time
        from pathlib import Path

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--json", type=Path, required=True,
                            help="Save a machine-readable audit report")
        args = parser.parse_args()
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        test_names = [test.id() for group in suite for test in group]
        started = time.perf_counter()
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        elapsed = time.perf_counter() - started
        s = np.arange(1, 5)
        K = (s[:, None] < (s + 0.5)[None, :]).astype(float)
        mean, variance = moments_from_matrix(K, 2, 2)
        em, ev, values = enumerated_moments(K, 2, 2)
        report = {
            "status": "passed" if result.wasSuccessful() else "failed",
            "tests_run": result.testsRun,
            "failures": len(result.failures), "errors": len(result.errors),
            "elapsed_seconds": elapsed,
            "python_version": platform.python_version(), "numpy_version": np.__version__,
            "tests": test_names,
            "coverage": {
                "random_kernel_scan_cases": 160,
                "random_event_graph_scan_cases": 25,
                "second_moment_formula_cases": 80,
                "boundary_cases": ["zero and single event", "zero subset count",
                                   "constant kernel", "single partner",
                                   "one deterministic side, one random side",
                                   "equal timestamps", "inclusive maximum gap",
                                   "time translation by 1e12", "kernel scaling down to 1e-100",
                                   "history window boundaries", "future-event exclusion"],
            },
            "proposal_example": {
                "kernel": "indicator(s<t); no exponential decay",
                "configurations": len(values),
                "analytic_mean": mean, "enumerated_mean": em,
                "analytic_variance": variance, "enumerated_variance": ev,
                "expected_mean": 2.5, "expected_variance": 35 / 36,
            },
            "reproduce": "python simulation/test_vctc.py --json simulation/results/math_checks.json",
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if result.wasSuccessful() else 1)
