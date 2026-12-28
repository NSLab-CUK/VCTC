"""Regression tests for narrow Base3 result repair and candidate validation."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import repair_base3 as repair
import numpy as np


class RepairChecks(unittest.TestCase):
    def fixture(self, root, negatives=0, corrupt_hash=False):
        events = np.array([[0, 1, 0.], [1, 2, .1], [2, 0, .2],
                           [0, 1, 1.1], [1, 0, 1.2]], float)
        window = dict(index=4, T=1., H=1., split='test')
        rows = []
        for seed in repair.SEEDS:
            blocks = list(repair.rs.candidate_blocks(events, 1., 1.,
                protocol='sampled' if negatives else 'full', seed=seed*100000+4, negatives=negatives))
            arrays = {k: np.concatenate([b[k] for b in blocks]) for k in ('pairs', 'y', 'state', 'weight')}
            if negatives:
                p = root/'candidates'/str(seed)/f'test_0004_neg{negatives}.npz'
                p.parent.mkdir(parents=True)
                np.savez(p, **arrays, T=1., candidate_sha256='bad' if corrupt_hash else repair.rs.candidate_sha256(**arrays))
            for state, name in ((None, 'overall'), (0, 'first'), (1, 'repeat')):
                mask = np.ones(len(arrays['y']), bool) if state is None else arrays['state'] == state
                metrics = repair.rs.fast_metrics(arrays['y'][mask], np.zeros(mask.sum()),
                    arrays['pairs'][mask], arrays['weight'][mask], False)
                row = dict(scenario='college', seed=seed, T=1., window=4, state=name,
                    model='Base3Frozen', protocol='sampled' if negatives else 'full', negatives=negatives,
                    **metrics, inference_seconds='nan', metric_seconds='9.000',
                    max_observed_process_rss_bytes='100', reused_deterministic_baseline='False',
                    advanced_combined_seconds='1.234000')
                rows.append(row)
                rows.append({**row, 'model': 'Untouched', 'AP': '0.123400', 'Brier': 'NaN'})
        path = root/'test'/f'window0004_neg{negatives}.csv';path.parent.mkdir(exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        path.with_suffix('.json').write_text(json.dumps(dict(T=1., completed_seeds=list(repair.SEEDS))))
        return events, window, path

    def test_full_repair_keeps_every_other_field_and_reuses_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);events, window, path = self.fixture(root)
            _, before = repair._read_rows(path.read_bytes())
            with mock.patch.object(repair.rs, 'candidate_blocks', wraps=repair.rs.candidate_blocks) as generate:
                result = repair._repair_window(events, dict(name='college', n_nodes=3), root, window, 0,
                    dict(T=1., changed=True, symmetric_difference=2))
                self.assertEqual(generate.call_count, 1)
            _, after = repair._read_rows(path.read_bytes())
            self.assertEqual(repair._nonbase_hash(before), repair._nonbase_hash(after))
            self.assertEqual(result['repaired_rows'], 15)
            side = json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(side['topKpolicy_version'], 2)
            self.assertEqual(len(side['candidate_sha256_by_seed']), 5)
            snapshot = path.read_bytes()
            result = repair._repair_window(events, dict(name='college', n_nodes=3), root, window, 0,
                dict(T=1., changed=True, symmetric_difference=2))
            self.assertEqual(result['status'], 'already_v2')
            self.assertEqual(snapshot, path.read_bytes())

    def test_invalid_candidate_hash_prevents_any_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);events, window, path = self.fixture(root, 20, True)
            original = path.read_bytes();side = path.with_suffix('.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                repair._repair_window(events, dict(name='college', n_nodes=3), root, window, 20,
                    dict(T=1., changed=True, symmetric_difference=2))
            self.assertEqual(original, path.read_bytes())
            self.assertEqual(side, path.with_suffix('.json').read_bytes())

    def test_audited_unchanged_window_preserves_csv_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);events, window, path = self.fixture(root)
            before = path.read_bytes()
            result = repair._repair_window(events, dict(name='college', n_nodes=3), root, window, 0,
                dict(T=1., changed=False, symmetric_difference=0))
            self.assertEqual(result['status'], 'audited_unchanged')
            self.assertEqual(before, path.read_bytes())


if __name__ == '__main__':
    unittest.main()
