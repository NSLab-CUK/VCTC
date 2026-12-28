"""Verify exact full-test coverage and export the TopSequential primary results."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from mechanism_suite import ROOT,write_json
import real_suite as rs


def main():
    out=ROOT/'topsequential_results';seeds=[11,22,33,44,55]
    states={'overall','first','repeat'};coverage=[];rows=[];invalid=[]
    cases=[('college','college',None),('email','email',None),('mathoverflow','mathoverflow',100),
           ('mathoverflow','mathoverflow_neg20',20),('mathoverflow','mathoverflow_neg500',500)]
    for dataset,folder,negative_count in cases:
        events,meta=rs.load_dataset(dataset)
        plan=rs.window_plan(events,meta['H']);tests=[w for w in plan if w['split']=='test']
        observed=[]
        for w in tests:
            path=out/folder/'windows'/f'{w["index"]}.json'
            if not path.exists():continue
            try:r=json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:invalid.append(str(path));continue
            present={(m['seed'],m['state']) for m in r['metrics']}
            if present!={(seed,state) for seed in seeds for state in states} or abs(r['window']['T']-w['T'])>1e-8:
                invalid.append(str(path));continue
            if dataset=='mathoverflow' and (r.get('candidate_protocol_version')!=2 or
                    set(r.get('candidate_sha256',{}))!={str(seed) for seed in seeds}):
                invalid.append(str(path));continue
            observed.append(w['index'])
            rows.extend(r['metrics'])
        coverage.append(dict(dataset=dataset,folder=folder,negative_count=negative_count,H=meta['H'],expected_test_windows=len(tests),
            observed_test_windows=len(observed),complete=len(observed)==len(tests),
            missing_indices=[w['index'] for w in tests if w['index'] not in observed],
            protocol=f'per-source per-state {negative_count} negatives; all known-node positives' if dataset=='mathoverflow' else 'full known-node ordered pairs',
            training_cutoffs=[w for w in plan if w['split']=='train'][-6:],
            validation_cutoffs=[w for w in plan if w['split']=='validation']))
    metrics=['AP','ROC_AUC','Brier','ECE10','Recall20','NDCG20']
    by_seed=defaultdict(list)
    for r in rows:
        for metric in metrics:
            value=r.get(metric)
            if value is not None and np.isfinite(value):by_seed[r['dataset'],r['seed'],r['state'],metric].append(value)
    groups=defaultdict(list)
    for (dataset,seed,state,metric),values in by_seed.items():groups[dataset,state,metric].append(float(np.mean(values)))
    summary=[dict(dataset=d,state=s,metric=m,seeds=len(v),mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else None)
             for (d,s,m),v in sorted(groups.items())]
    if summary:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    if rows:
        with (out/'window_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            keys=sorted(set().union(*(r.keys() for r in rows)))
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    complete=all(c['complete'] for c in coverage) and not invalid
    primary_complete=all(c['complete'] for c in coverage[:3]) and not invalid
    manifest=dict(completed=complete,primary_completed=primary_complete,extensions_completed=all(c['complete'] for c in coverage[3:]),model='TopSequential41_q3_u6_RF',seeds=seeds,features_per_snapshot=41,
        candidate_protocol_version=2,candidate_seed_rule='seed*100000+window_index',
        total_features=123,history_snapshots=3,training_cutoffs=6,
        expected_test_windows=sum(c['expected_test_windows'] for c in coverage),
        observed_test_windows=sum(c['observed_test_windows'] for c in coverage),coverage=coverage,invalid_files=invalid,
        scope='Three primary benchmarks plus MathOverflow 20/500 negative-target sensitivity; extensions reuse primary trained models',
        predictor='State-specific RF; select max_depth in {6,12}, trees in {50,100} on all validation cutoffs; freeze during test',
        training_adaptation='Use only latest six training cutoffs (u=6), not all training cutoffs used by VCTC; apply IPW instead of author oversampling',
        graph_adaptation='Undirected direction-union snapshots; directed forecast labels and history risk states retained',
        numerical_adaptation='Exact sparse/isolate algebra; retain all singular values tied at rank threshold within 32 machine eps',
        verification={'test_count':6,'author_comparison':'all 41 columns on three small graphs with/without isolates and distinct cutoff singular values',
                       'additional_checks':['complete threshold-tie subspace','strict history-only 3 snapshots','exact isolate feature-row compression',
                           'cutoff-specific sampled candidate seeds equal main CPU for all five seeds', 'canonical NPZ cache preferred and hash checked']},
        outputs=['summary.csv','window_metrics.csv'],
        upstream_commit='ef085886e247b001ec4a49ef0f3c829999dc3e0e')
    write_json(out/('manifest.json' if complete else 'incomplete_audit.json'),manifest)
    if primary_complete:write_json(out/'primary_manifest.json',dict(manifest,completed=True,
        scope='Three primary benchmarks only',coverage=coverage[:3],
        expected_test_windows=sum(c['expected_test_windows'] for c in coverage[:3]),
        observed_test_windows=sum(c['observed_test_windows'] for c in coverage[:3])))
    print(f'TopSequential completed={complete}; windows={manifest["observed_test_windows"]}/{manifest["expected_test_windows"]}')


if __name__=='__main__':main()
