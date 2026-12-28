"""Targeted, resumable Base3 top-K policy-v2 repair of completed CPU windows.

Only Base3Frozen rows are replaced. Every other method's original CSV field
strings are checked unchanged, and original Base3 rows are retained in the
sidecar audit. A completed marker requires all declared test windows/protocols.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import time

import real_suite as rs
import numpy as np
from advanced_baselines import FrozenBase3
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 22, 33, 44, 55)
STATES = ('overall', 'first', 'repeat')
METHOD = 'Base3Frozen'
VERSION = 2


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.base3.part')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def _nonbase_hash(rows):
    data = [r for r in rows if r['model'] != METHOD]
    return _sha(json.dumps(data, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def _read_rows(data):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    rows = list(reader)
    return reader.fieldnames, rows


def _base_rows(rows, dataset, index, negatives):
    result = {}
    for row in rows:
        if row['model'] != METHOD:
            continue
        key = (int(row['seed']), row['state'])
        if key in result:
            raise ValueError(f'Duplicate Base3 row: {key}')
        if row['scenario'] != dataset or int(row['window']) != index or int(row['negatives']) != negatives:
            raise ValueError('Base3 row identity does not match output path')
        result[key] = row
    expected = {(seed, state) for seed in SEEDS for state in STATES}
    if set(result) != expected:
        raise ValueError(f'Incomplete Base3 rows: {sorted(expected-set(result))}')
    return result


def _check_counts(old, y, weights):
    if int(old['candidates']) != len(y) or int(old['positives']) != int(y.sum()):
        raise ValueError('Canonical candidates disagree with original Base3 counts')
    prevalence = float(np.average(y, weights=weights))
    if not np.isclose(float(old['weighted_prevalence']), prevalence, rtol=2e-7, atol=1e-12):
        raise ValueError('Canonical candidates disagree with original weighted prevalence')


def _replace_rows(rows, replacements):
    """Return string-valued rows, preserving every non-Base3 field exactly."""
    result = []
    for old in rows:
        new = old.copy()
        if old['model'] == METHOD:
            values = replacements[(int(old['seed']), old['state'])]
            for key, value in values.items():
                if key not in new:
                    raise ValueError(f'Unknown output field: {key}')
                new[key] = str(value)
        result.append(new)
    if _nonbase_hash(rows) != _nonbase_hash(result):
        raise AssertionError('A non-Base3 field changed')
    return result


def _candidates(events, window, outdir, seed, negatives, sidecar):
    cache = outdir/'candidates'/str(seed)/f"test_{window['index']:04d}_neg{negatives}.npz"
    if negatives and cache.exists():
        with np.load(cache) as data:
            arrays = {key: data[key].copy() for key in ('pairs', 'y', 'state', 'weight')}
            if 'T' in data and not np.isclose(float(data['T']), window['T'], rtol=0, atol=1e-9):
                raise ValueError(f'Wrong candidate cutoff: {cache}')
            stored_hash = str(data['candidate_sha256'].item()) if 'candidate_sha256' in data else None
        source = 'canonical CPU candidate NPZ'
    else:
        blocks = list(rs.candidate_blocks(events, window['T'], window['H'],
            protocol='sampled' if negatives else 'full', seed=seed*100000+window['index'],
            negatives=negatives, block_size=131072))
        arrays = {key: np.concatenate([b[key] for b in blocks]) for key in ('pairs', 'y', 'state', 'weight')}
        stored_hash = None
        source = 'canonical CPU deterministic replay' if negatives else 'complete known-node ordered-pair enumeration'
    digest = rs.candidate_sha256(**arrays)
    original_hash = sidecar.get('candidate_sha256_by_seed', {}).get(str(seed))
    for previous in (stored_hash, original_hash):
        if previous and previous != digest:
            raise ValueError(f'Candidate fingerprint mismatch for seed {seed}')
    return arrays, digest, source


def _repair_window(events, meta, outdir, window, negatives, policy_audit):
    path = outdir/'test'/f"window{window['index']:04d}_neg{negatives}.csv"
    sidepath = path.with_suffix('.json')
    if not path.exists() or not sidepath.exists():
        return dict(index=window['index'], negatives=negatives, status='missing')
    original = path.read_bytes()
    side_original = sidepath.read_bytes()
    fields, rows = _read_rows(original)
    sidecar = json.loads(side_original)
    if not set(SEEDS).issubset(sidecar.get('completed_seeds', [])):
        return dict(index=window['index'], negatives=negatives, status='incomplete_seeds')
    old = _base_rows(rows, meta['name'], window['index'], negatives)
    if int(sidecar.get('topKpolicy_version', 0)) >= VERSION:
        return dict(index=window['index'], negatives=negatives, status='already_v2')
    if not np.isclose(float(sidecar['T']), window['T'], rtol=0, atol=1e-9):
        raise ValueError('Sidecar cutoff mismatch')
    if not np.isclose(float(policy_audit['T']), window['T'], rtol=0, atol=1e-9):
        raise ValueError('Top-K audit cutoff mismatch')
    started = time.perf_counter()
    audit = dict(policy_version=VERSION, changed_top_set=bool(policy_audit['changed']),
        symmetric_difference=policy_audit['symmetric_difference'],
        original_csv_sha256=_sha(original), unchanged_nonbase_fields_sha256=_nonbase_hash(rows),
        original_base3_rows=list(old.values()), seeds=list(SEEDS),
        policy='history-known nodes; descending float32 popularity, then descending node ID',
        candidate_checks='Original candidate count, positives and weighted prevalence; canonical SHA256 when recomputed',
        timing_note='Only repaired Base3 inference/metric timings are new; advanced_combined_seconds retains the original shared advanced-method measurement')
    if policy_audit['changed']:
        tick = time.perf_counter()
        model = FrozenBase3(events, window['T'], meta['n_nodes'])
        audit['model_prepare_seconds'] = time.perf_counter()-tick
        replacements = {}
        fingerprints = {}
        sources = {}
        cached = None
        for seed in SEEDS:
            if cached is None:
                arrays, digest, source = _candidates(events, window, outdir, seed, negatives, sidecar)
                pairs, y, state, weight = (arrays[k] for k in ('pairs', 'y', 'state', 'weight'))
                tick = time.perf_counter()
                scores = np.empty(len(y), np.float32)  # identical storage precision to the CPU suite
                for start in range(0, len(y), 131072):
                    sl = slice(start, start+131072)
                    scores[sl] = model.score(pairs[sl])
                inference_seconds = time.perf_counter()-tick
                metrics = {}
                for risk, name in ((None, 'overall'), (0, 'first'), (1, 'repeat')):
                    mask = np.ones(len(y), bool) if risk is None else state == risk
                    _check_counts(old[(seed, name)], y[mask], weight[mask])
                    tick = time.perf_counter()
                    values = rs.fast_metrics(y[mask], scores[mask], pairs[mask], weight[mask], probability=False)
                    values.update(inference_seconds=inference_seconds, metric_seconds=time.perf_counter()-tick,
                        max_observed_process_rss_bytes=rs.resident_bytes() or 0, reused_deterministic_baseline=False)
                    metrics[name] = values
                if not negatives:
                    cached = (metrics, digest, source)
                del arrays, pairs, y, state, weight, scores
            else:
                metrics, digest, source = cached
            for name in STATES:
                values = metrics[name].copy()
                if not negatives and seed != SEEDS[0]:
                    # Full candidates are identical for all seeds, but verify
                    # their original rows before reusing deterministic metrics.
                    reference = old[(SEEDS[0], name)]
                    for key in ('candidates', 'positives', 'weighted_prevalence'):
                        if old[(seed, name)][key] != reference[key]:
                            raise ValueError('Seed-dependent full-candidate metadata')
                    values.update(inference_seconds=0., metric_seconds=0., reused_deterministic_baseline=True)
                replacements[(seed, name)] = values
            old_hash = sidecar.get('candidate_sha256_by_seed', {}).get(str(seed))
            if old_hash and old_hash != digest:
                raise ValueError(f'Full-candidate fingerprint mismatch for seed {seed}')
            fingerprints[str(seed)] = digest
            sources[str(seed)] = source
        new_rows = _replace_rows(rows, replacements)
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(new_rows)
        payload = stream.getvalue().encode('utf-8')
        _, verified = _read_rows(payload)
        if _nonbase_hash(verified) != audit['unchanged_nonbase_fields_sha256']:
            raise AssertionError('CSV roundtrip changed a non-Base3 field')
        sidecar['candidate_sha256_by_seed'] = fingerprints
        audit.update(action='recomputed Base3Frozen only', candidate_sources=sources,
            repaired_csv_sha256=_sha(payload), repaired_rows=len(replacements))
    else:
        payload = original
        audit.update(action='audited unchanged eligible top set; no recomputation',
            repaired_csv_sha256=_sha(payload), repaired_rows=0)
    audit['seconds'] = time.perf_counter()-started
    sidecar['topKpolicy_version'] = VERSION
    sidecar['base3_repair'] = audit
    # Detect concurrent writers before each window transaction. A crash after
    # the CSV replace leaves a v1 sidecar and is safely recomputed on resume.
    if path.read_bytes() != original or sidepath.read_bytes() != side_original:
        raise RuntimeError('Window changed during targeted repair; refusing overwrite')
    if payload != original:
        temporary = path.with_suffix('.csv.base3.part')
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    _atomic_json(sidepath, sidecar)
    result = dict(index=window['index'], negatives=negatives, status='repaired' if policy_audit['changed'] else 'audited_unchanged',
        seconds=audit['seconds'], repaired_rows=audit['repaired_rows'])
    print(f"BASE3 {meta['name']} {window['index']} neg={negatives} {result['status']} seconds={audit['seconds']:.2f}", flush=True)
    return result


def run(dataset, outdir):
    """Repair available completed windows; return a strict completion audit."""
    outdir = Path(outdir)
    policy = json.loads((ROOT/'base3_topk_audit.json').read_text(encoding='utf-8'))
    events, meta = rs.load_dataset(dataset)
    if policy['policy_version'] != VERSION or policy['data_sha256'][dataset] != meta['sha256']:
        raise ValueError('Policy audit version or dataset fingerprint mismatch')
    plans = [w for w in rs.window_plan(events, meta['H']) if w['split'] == 'test']
    audit_by_index = {r['index']: r for r in policy['datasets'][dataset]}
    if set(audit_by_index) != {w['index'] for w in plans}:
        raise ValueError('Policy audit does not cover precisely the expected test cutoffs')
    protocols = (100, 20, 500) if dataset == 'mathoverflow' else (0,)
    records = []
    with threadpool_limits(limits=2):
        for window in plans:
            for negatives in protocols:
                records.append(_repair_window(events, meta, outdir, window, negatives, audit_by_index[window['index']]))
    missing = [r for r in records if r['status'] not in ('already_v2', 'repaired', 'audited_unchanged')]
    report = dict(completed=not missing, dataset=dataset, topKpolicy_version=VERSION,
        expected_windows=len(plans)*len(protocols), observed_windows=len(records)-len(missing),
        expected_base3_rows=len(plans)*len(protocols)*len(SEEDS)*len(STATES),
        protocols=list(protocols), seeds=list(SEEDS), data_sha256=meta['sha256'],
        only_recomputed_method=METHOD, nonbase_preservation='Every original string field checked identical',
        records=records, missing=missing)
    target = outdir/('completed_base3_repair.json' if report['completed'] else 'incomplete_base3_repair.json')
    _atomic_json(target, report)
    print(f"BASE3 GATE {dataset} {report['observed_windows']}/{report['expected_windows']} completed={report['completed']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*rs.DATASETS, 'all'), default='all')
    parser.add_argument('--outdir', type=Path)
    args = parser.parse_args()
    if args.dataset == 'all' and args.outdir:
        parser.error('--outdir requires a single --dataset')
    for dataset in rs.DATASETS if args.dataset == 'all' else (args.dataset,):
        run(dataset, args.outdir or ROOT/'real_results'/dataset)


if __name__ == '__main__':
    main()
