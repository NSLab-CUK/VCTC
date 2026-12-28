"""Replot proposal Figure 5 from the completed resource measurements.

Run from the repository root with ``python simulation/plot_runtime_scaling.py``.
The command validates the 60 recorded workers and writes the English PDF/PNG
figure plus its input fingerprints. It does not run or alter experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '_deps'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib_cache'))

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

NAMES = {'collegemsg': 'CollegeMsg', 'email': 'email', 'mathoverflow': 'MathOverflow'}
COLORS = {'collegemsg': '#2166AC', 'email': '#D48132', 'mathoverflow': '#26856C'}
MARKERS = {'collegemsg': 'o', 'email': 's', 'mathoverflow': '^'}
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
SEEDS = (11, 22, 33, 44, 55)
SIZES = (1000, 10000, 100000)


def read_records():
    directory = ROOT / 'mechanism_results'
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not manifest.get('completed') or manifest.get('observed_scaling_workers') != 60:
        raise ValueError('The mechanism completion gate must certify all 60 scaling workers')
    expected = {(dataset, fraction, seed) for dataset in NAMES
                for fraction in FRACTIONS for seed in SEEDS}
    records = {}
    hashes = {str(manifest_path.relative_to(ROOT)): hashlib.sha256(manifest_path.read_bytes()).hexdigest()}
    for path in sorted((directory / 'scaling').glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        key = (record['dataset'], record['fraction'], record['seed'])
        if key in records or key not in expected:
            raise ValueError(f'Unexpected or duplicate scaling worker {path.name}')
        measurements = record['candidate_timings']
        if tuple(row['candidates'] for row in measurements) != SIZES:
            raise ValueError(f'Incomplete candidate-size panel in {path.name}')
        for row in measurements:
            if not row['finite'] or row['matrix_bytes'] != row['candidates'] * 30 * 4:
                raise ValueError(f'Invalid 30-column float32 feature matrix in {path.name}')
            if not np.isfinite(row['score_seconds']) or row['score_seconds'] <= 0:
                raise ValueError(f'Invalid assembly time in {path.name}')
        for field in ('feature_seconds', 'peak_working_set', 'window_events'):
            if not np.isfinite(record[field]) or record[field] <= 0:
                raise ValueError(f'Invalid {field} in {path.name}')
        if record['cutoff_rule'] != 'time of the 80th event percentile':
            raise ValueError(f'Unexpected timing cutoff in {path.name}')
        records[key] = record
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if set(records) != expected:
        raise ValueError('The recorded worker set differs from the declared 3 x 4 x 5 design')
    return records, hashes


def mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main():
    records, hashes = read_records()
    destination = ROOT.parent / 'paper' / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
        'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlelocation': 'left',
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.5), layout='constrained')
    coordinates = []
    for dataset, label in NAMES.items():
        event_points = []
        for fraction in FRACTIONS:
            group = [records[dataset, fraction, seed] for seed in SEEDS]
            point = {
                'dataset': dataset, 'fraction': fraction,
                'events_mean': float(np.mean([r['window_events'] for r in group])),
                'backend_seconds_mean_sd': mean_sd([r['feature_seconds'] for r in group]),
                'process_peak_MiB_mean_sd': mean_sd([r['peak_working_set'] / 2**20 for r in group]),
            }
            event_points.append(point)
            coordinates.append(point)
        style = dict(color=COLORS[dataset], marker=MARKERS[dataset], markersize=4,
                     linewidth=1.35, capsize=2, elinewidth=0.8, label=label)
        x = [r['events_mean'] for r in event_points]
        for ax, field in ((axes[0, 0], 'backend_seconds_mean_sd'),
                          (axes[0, 1], 'process_peak_MiB_mean_sd')):
            ax.errorbar(x, [r[field][0] for r in event_points],
                        yerr=[r[field][1] for r in event_points], **style)
        full = [records[dataset, 1.0, seed] for seed in SEEDS]
        timings = [mean_sd([r['candidate_timings'][i]['score_seconds'] for r in full])
                   for i in range(len(SIZES))]
        axes[1, 0].errorbar(SIZES, [t[0] for t in timings], yerr=[t[1] for t in timings], **style)
        coordinates.append({'dataset': dataset, 'fraction': 1.0, 'candidate_rows': SIZES,
                            'assembly_seconds_mean_sd': timings})

    # Every saved matrix has the same float32 schema, so all dataset/seed curves
    # coincide. Plot the measured array sizes once rather than overlaying them.
    matrix_mib = [records['collegemsg', 1.0, 11]['candidate_timings'][i]['matrix_bytes'] / 2**20
                  for i in range(len(SIZES))]
    axes[1, 1].plot(SIZES, matrix_mib, 'D-', color='#4A4A4A', markersize=4, linewidth=1.35)
    axes[1, 1].text(0.05, 0.92, 'Same array size in all runs\n30 columns, float32',
                    transform=axes[1, 1].transAxes, va='top', fontsize=8)
    axes[0, 0].set(title='(a) Historical feature construction',
                   xlabel='Retained events in history window', ylabel='Elapsed time (s)', yscale='log')
    axes[0, 1].set(title='(b) Fresh-process peak memory',
                   xlabel='Retained events in history window', ylabel='Peak working set (MiB)', ylim=(0, 260))
    axes[1, 0].set(title='(c) Candidate feature assembly',
                   xlabel='Candidate rows', ylabel='Elapsed time (s)', yscale='log')
    axes[1, 1].set(title='(d) Candidate matrix storage',
                   xlabel='Candidate rows', ylabel='Array allocation (MiB)', yscale='log')
    for ax in axes.flat:
        ax.set_xscale('log')
        ax.grid(which='major', alpha=0.22, linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale() == 'log':
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].legend(loc='upper left', frameon=False, fontsize=8)
    fig.savefig(destination / 'runtime_scaling.pdf', bbox_inches='tight')
    fig.savefig(destination / 'runtime_scaling.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    provenance = {
        'source_design': 'Proposal Figure 5: elapsed time and memory versus events and candidates',
        'workers': 60, 'seeds': SEEDS, 'event_retention_fractions': FRACTIONS,
        'candidate_rows': SIZES, 'threads_per_worker': 2,
        'error_bars': 'sample standard deviation across five recorded seed/worker runs',
        'candidate_matrix_MiB': matrix_mib, 'coordinates': coordinates,
        'peak_process_MiB_max': max(r['peak_working_set'] for r in records.values()) / 2**20,
        'scope': 'One fixed cutoff per network; timing only; classifier inference excluded',
        'memory_scope': 'Whole-worker peak includes libraries, loaded data, backend, and all candidate sizes; matrix storage is saved ndarray.nbytes',
        'input_sha256': hashes,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (destination / 'runtime_scaling.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print('Validated 60 recorded workers and 180 candidate-size measurements; wrote runtime_scaling.pdf/png/json')


if __name__ == '__main__':
    main()
