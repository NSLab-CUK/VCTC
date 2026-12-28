"""Stratified audits and isolated-process scaling measurements for real panels."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict

from mechanism_suite import ROOT,DATA_FILES,load_raw_dataset,write_json,peak_working_set,quantile_strata
import numpy as np


def structural_covariates(events,T,W,pairs):
    history=events[(events[:,2]>=T-W)&(events[:,2]<T)]
    incoming=defaultdict(set);outgoing=defaultdict(set);activity=defaultdict(int)
    for u,v,_ in history:
        u,v=int(u),int(v);outgoing[u].add(v);incoming[v].add(u);activity[u]+=1;activity[v]+=1
    degree={u:len(incoming[u])+len(outgoing[u]) for u in incoming.keys()|outgoing.keys()}
    d=np.array([degree.get(int(u),0)+degree.get(int(v),0) for u,v in pairs],float)
    med=np.array([max((activity[w] for w in outgoing[int(u)]&incoming[int(v)]),default=0) for u,v in pairs],float)
    return d,med


def augment_panels(output):
    from sklearn.metrics import average_precision_score
    rows=[];results=[]
    for dataset in DATA_FILES:
        paths=sorted((output/dataset).glob('*/seed*/result.json'))
        if not paths:continue
        events,meta=load_raw_dataset(dataset)
        for path in paths:
            result=json.loads(path.read_text(encoding='utf-8'));results.append(result)
            tests=[w for w in result['plan'] if w['split']=='test']
            for wi,test in enumerate(tests):
                saved=np.load(path.parent/f'test_{wi}.npz')
                degree,mediator_activity=structural_covariates(events,test['T'],result['W'],saved['pairs'])
                # Fixed physical cutpoints avoid test-fitted thresholds or cutpoint
                # instability across seeds and datasets. Empty bins are reported.
                dimensions={'endpoint_degree':(degree,[0,5,20,100]),
                            'mediator_activity':(mediator_activity,[0,5,20,100]),
                            'Q':(saved['Q'],[0,1,5,20]),
                            'variance':(saved['V'],[0,1e-12,1e-3,1.])}
                for dimension,(values,cuts) in dimensions.items():
                    ids=np.searchsorted(cuts,values,side='left')
                    for state in (0,1):
                        for group in range(len(cuts)+1):
                            mask=(ids==group)&(saved['state']==state)
                            for model in ('A0','A1','A4','A5'):
                                positives=int(saved['y'][mask].sum())
                                rows.append(dict(dataset=dataset,variant=result['variant'],seed=result['seed'],T=test['T'],
                                    state=state,dimension=dimension,bin=group,candidates=int(mask.sum()),positives=positives,
                                    model=model,AP=float(average_precision_score(saved['y'][mask],saved[model][mask],
                                      sample_weight=saved['weight'][mask])) if positives else None))
        print(f'AUGMENT {dataset} configurations={len(paths)}',flush=True)
    if rows:
        with (output/'structural_strata.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    grouped=defaultdict(list)
    for result in results:
        for row in result['metrics']:
            if row['AP'] is not None:grouped[result['dataset']['dataset'],result['variant'],result['seed'],row['method'],row['stratum']].append(row['AP'])
    seed_group=defaultdict(list)
    for (dataset,variant,seed,model,stratum),values in grouped.items():
        seed_group[dataset,variant,model,stratum].append(float(np.mean(values)))
    for (dataset,variant,model,stratum),values in seed_group.items():
        summary.append(dict(dataset=dataset,variant=variant,model=model,stratum=stratum,seeds=len(values),
                            AP_mean=float(np.mean(values)),AP_sd=float(np.std(values,ddof=1)) if len(values)>1 else None))
    if summary:
        with (output/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    # Paired differences use only variants with exactly shared test cutoffs.
    # Horizon changes are deliberately omitted because their labels differ.
    lookup={(r['dataset']['dataset'],r['variant'],r['seed']):r for r in results}
    differences=defaultdict(list)
    for result in results:
        dataset=result['dataset']['dataset'];variant=result['variant'];seed=result['seed']
        base=lookup.get((dataset,'baseline',seed))
        if base is None or variant=='baseline' or result['H']!=base['H']:continue
        reference={(m['T'],m['method'],m['stratum']):m['AP'] for m in base['metrics']}
        groups=defaultdict(list)
        for row in result['metrics']:
            ref=reference.get((row['T'],row['method'],row['stratum']))
            value=row['AP']-ref if ref is not None and row['AP'] is not None else np.nan
            groups[row['method'],row['stratum']].append((row['T'],value))
        for (model,stratum),values in groups.items():
            array=np.array([v[1] for v in sorted(values)])
            if np.isfinite(array).any():differences[dataset,variant,model,stratum].append(array)
    rng=np.random.default_rng(20261031);paired=[]
    for (dataset,variant,model,stratum),seeds in differences.items():
        draws=[]
        for _ in range(1000):
            means=[]
            n=len(seeds[0]);starts=rng.integers(0,n,int(np.ceil(n/2)))
            chosen=np.concatenate([(j+np.arange(2))%n for j in starts])[:n]
            for idx in rng.integers(0,len(seeds),len(seeds)):
                x=seeds[idx]
                if len(x)!=n:raise ValueError('Paired sensitivity calendar mismatch')
                if np.isfinite(x[chosen]).any():means.append(float(np.nanmean(x[chosen])))
            if means:draws.append(float(np.mean(means)))
        paired.append(dict(dataset=dataset,variant=variant,model=model,stratum=stratum,
            AP_difference=float(np.mean([np.nanmean(x) for x in seeds])),lower95=float(np.quantile(draws,.025)),
            upper95=float(np.quantile(draws,.975)),seeds=len(seeds),
            inference='exploratory resampling of sampling seeds with shared paired two-position blocks across seeds from the same observed network; full panel grid retains undefined windows; not dense-time blocks'))
    write_json(output/'paired_sensitivity.json',paired)
    if paired:
        with (output/'paired_sensitivity.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    write_json(output/'coverage.json',dict(configurations=len(results),datasets=sorted({r['dataset']['dataset'] for r in results}),
        variants=sorted({r['variant'] for r in results}),candidate_protocol='auxiliary cutoff panel with all known-node positives and global risk-state negative sampling',
        structural_bins={'endpoint_degree':[0,5,20,100],'mediator_activity':[0,5,20,100],'Q':[0,1,5,20],'variance':[0,1e-12,1e-3,1]},
        metric='IPW average precision, averaged across defined windows within each seed, then equal seed weights',
        matched_analysis='descriptive outcome differences in residual within C/activity quantile cells; not causal'))


def select_binned(output):
    """Choose bin width separately by state from validation AP, not test AP."""
    from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
    results=[]
    for dataset in DATA_FILES:
        paths=sorted((output/dataset).glob('binned_*/seed*/result.json'))
        by_seed=defaultdict(list)
        for path in paths:
            data=json.loads(path.read_text(encoding='utf-8'))
            by_seed[data['seed']].append((path,data))
        for seed,choices in by_seed.items():
            selected={}
            for state in (0,1):
                best=None
                for path,data in choices:
                    val=next((r['validation_AP'] for r in data['selections'] if r['method']=='A4' and r['state']==state),-1.)
                    if best is None or val>best[0]:best=(val,path,data)
                selected[state]=best
            first=choices[0][1]
            tests=[w for w in first['plan'] if w['split']=='test']
            metrics=[]
            for wi,window in enumerate(tests):
                data=np.load(selected[0][1].parent/f'test_{wi}.npz');scores=np.zeros(len(data['y']))
                for state in (0,1):
                    other=np.load(selected[state][1].parent/f'test_{wi}.npz')
                    if not np.array_equal(data['pairs'],other['pairs']):raise ValueError('Binned candidate mismatch')
                    mask=data['state']==state;scores[mask]=other['A4'][mask]
                for state,name in [(None,'overall'),(0,'first'),(1,'repeat')]:
                    mask=np.ones(len(scores),bool) if state is None else data['state']==state
                    y,s,w=data['y'][mask],scores[mask],data['weight'][mask]
                    metrics.append(dict(T=window['T'],state=name,AP=float(average_precision_score(y,s,sample_weight=w)) if y.sum() else None,
                        AUC=float(roc_auc_score(y,s,sample_weight=w)) if 0<y.sum()<len(y) else None,
                        Brier=float(brier_score_loss(y,s,sample_weight=w))))
            results.append(dict(dataset=dataset,seed=seed,selected_widths={state:choice[2]['bin_width'] for state,choice in selected.items()},
                selected_validation_AP={state:choice[0] for state,choice in selected.items()},metrics=metrics,
                selection='state-specific maximum validation A4 AP among fixed H and 3H bins; test labels unused for selection'))
    write_json(output/'binned_validation_selected.json',results)


def export_matching(output):
    """Export completed descriptive H1 matches without dropping empty cells."""
    rows=[];grouped=defaultdict(list)
    for dataset in DATA_FILES:
        for path in sorted((output/dataset).glob('*/seed*/result.json')):
            r=json.loads(path.read_text(encoding='utf-8'))
            for match in r.get('matching',[]):
                row=dict(dataset=dataset,variant=r['variant'],seed=r['seed'],H=r['H'],W=r['W'],
                    T=match['T'],state=match['state'],standardized_difference=match['standardized_difference'],
                    matched_cells=match['matched_cells'],matched_positives=match['matched_positives'],
                    all_positives=match['all_positives'])
                rows.append(row);grouped[dataset,r['variant'],match['state']].append(row)
    if rows:
        with (output/'matching.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for (dataset,variant,state),records in sorted(grouped.items()):
        seed_values=[]
        for seed in [11,22,33,44,55]:
            values=[r['standardized_difference'] for r in records if r['seed']==seed and r['standardized_difference'] is not None]
            if values:seed_values.append(float(np.mean(values)))
        summary.append(dict(dataset=dataset,variant=variant,state=state,
            window_seed_records=len(records),eligible_window_seed_records=sum(r['standardized_difference'] is not None for r in records),
            seeds_with_eligible_matches=len(seed_values),mean_standardized_difference=float(np.mean(seed_values)) if seed_values else None,
            matched_positive_records=sum(r['matched_positives'] for r in records),
            all_positive_records=sum(r['all_positives'] for r in records)))
    write_json(output/'matching_summary.json',dict(
        interpretation='Descriptive within C/activity cells; not a causal estimate or calibrated significance test',
        controls='C and sum of four log endpoint in/out event activities; empirical five-quantile cells with duplicate cuts collapsed',
        eligibility='At least two positive and two negative candidates and nonzero residual variance within a cell',
        weighting='IPW within cells; aggregate cells by positive weight, then eligible windows within seed, then seeds',
        counting='Window-seed records repeat the same underlying positive events across sampling seeds; not independent event counts',
        rows=summary))


def finalize_manifest(output):
    expected=[];missing=[];invalid=[];records=[]
    seeds=[11,22,33,44,55]
    for dataset in DATA_FILES:
        H=7. if dataset=='mathoverflow' else 1.
        variants=['baseline','A8_shuffle',f'binned_{H:g}',f'binned_{3*H:g}',
                  'W30H','tau_quarter','tau_four','kappa1','kappa20','train_0.25','train_0.5']
        if dataset=='collegemsg':variants+=['H3','H7']
        for variant in variants:
            for seed in seeds:
                rel=f'{dataset}/{variant}/seed{seed}/result.json';expected.append(rel)
                path=output/rel
                if not path.exists():missing.append(rel);continue
                r=json.loads(path.read_text(encoding='utf-8'))
                h=r['H'];duration=r['dataset']['duration_days']
                warmup=30*h if 31*h<=.6*duration else 7*h
                valid=(r.get('common_warmup')==warmup and r.get('negative_budget_per_state')==2000
                    and r.get('training_fraction_protocol','').startswith('uniform outcome-stratified')
                    and len(r['plan'])==15 and len([w for w in r['plan'] if w['split']=='test'])==4
                    and len(list(path.parent.glob('test_*.npz')))==4)
                if not valid:invalid.append(rel)
                else:records.append(r)
    scale=[]
    for dataset in DATA_FILES:
        for fraction in (.1,.25,.5,1.):
            for seed in seeds:
                path=output/'scaling'/f'{dataset}_{fraction:g}_seed{seed}.json'
                if not path.exists():missing.append(str(path.relative_to(output)));continue
                record=json.loads(path.read_text())
                if record.get('cutoff_rule')!='time of the 80th event percentile':
                    invalid.append(str(path.relative_to(output)));continue
                for row in record['candidate_timings']:
                    scale.append(dict(dataset=dataset,fraction=fraction,seed=seed,
                       history_events=record['history_events'],window_events=record['window_events'],
                       feature_seconds=record['feature_seconds'],peak_working_set=record['peak_working_set'],**row))
    if scale:
        with (output/'scaling.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(scale[0]));w.writeheader();w.writerows(scale)
    completed=not missing and not invalid and len(records)==175 and len(scale)==180
    if completed:export_matching(output)
    manifest=dict(completed=completed,expected_configurations=175,observed_final_configurations=len(records),
        expected_scaling_workers=60,observed_scaling_workers=len(scale)//3,missing=missing,invalid_protocol=invalid,
        expected_files=expected,seeds=seeds,panels_per_configuration={'train':8,'validation':3,'test':4},
        sampling='All known-node positives; up to 2000 uniformly sampled negatives per complete history state, with exact inverse inclusion weights',
        cutoffs='Uniformly spaced among complete nonoverlapping H windows in calendar 60/20/20 partitions; common 30H warmup, or 7H when 30H leaves no training label',
        scope='Auxiliary cutoff-panel experiments, separate from full rolling main benchmarks',
        training_fraction='Outcome-stratified random sample over full training panel; additional inverse inclusion weights',
        baseline_models=['A0','A1','A4','A5'],
        outputs=['summary.csv','paired_sensitivity.csv','structural_strata.csv','binned_validation_selected.json','scaling.csv',
                 'matching.csv','matching_summary.json'],
        validation_checks={'mechanism_unit_tests':8,'binned_random_complete_enumeration_cases':30},
        limitations=['Only four test cutoffs per auxiliary configuration',
          'IPW AP is an empirical estimate, not an unbiased full-candidate AP',
          'H1 matching is descriptive and controls coarse C/activity strata, not causal confounding',
          'Paired panel block intervals preserve panel order but are not dense-calendar block intervals'],
        plans={f'{r["dataset"]["dataset"]}/{r["variant"]}':r['plan'] for r in records if r['seed']==11})
    if completed:write_json(output/'manifest.json',manifest)
    else:write_json(output/'incomplete_audit.json',manifest)
    print(f'FINAL GATE completed={completed} configurations={len(records)}/175 scaling={len(scale)//3}/60',flush=True)


def scale_worker(dataset,fraction,seed,output):
    # Every worker starts a fresh interpreter so its peak is not inherited from a
    # previous, larger benchmark. The reported peak includes interpreter/imports.
    import run_experiments
    from scalable_features import WindowFeatures
    from threadpoolctl import threadpool_limits
    events,meta=load_raw_dataset(dataset)
    H=7. if dataset=='mathoverflow' else 1.
    event_index=min(len(events)-1,int(.8*len(events)))
    T=float(np.nextafter(events[event_index,2],np.inf));W=30*H
    hist=events[events[:,2]<T];rng=np.random.default_rng(seed)
    k=max(1,int(np.ceil(len(hist)*fraction)))
    selected=hist[np.sort(rng.choice(len(hist),k,replace=False))]
    with threadpool_limits(limits=2):
        started=time.perf_counter()
        backend=WindowFeatures(selected,T,W,W/2,H,min(3*H,W),H,baselines=False)
        feature_seconds=time.perf_counter()-started
        nodes=np.unique(selected[:,:2]).astype(int);n=len(nodes)
        timings=[]
        for requested in (1000,10000,100000):
            count=min(requested,n*(n-1));flat=rng.choice(n*(n-1),count,replace=False)
            u=flat//(n-1);v=flat%(n-1);v+=v>=u
            pairs=np.column_stack((nodes[u],nodes[v]))
            started=time.perf_counter();matrix=backend.matrix(pairs)
            timings.append(dict(candidates=count,score_seconds=time.perf_counter()-started,
                                  matrix_bytes=matrix.nbytes,finite=bool(np.isfinite(matrix).all())))
        record=dict(dataset=dataset,seed=seed,fraction=fraction,history_events=len(selected),
            cutoff_rule='time of the 80th event percentile',T=T,W=W,
            window_events=int(np.sum(selected[:,2]>=T-W)),known_nodes=n,feature_seconds=feature_seconds,
            backend_audit=backend.audit,candidate_timings=timings,peak_working_set=peak_working_set(),
            memory_definition='fresh-worker process peak working set including loaded libraries and data',
            sampling='uniform event subsample from pre-cutoff history; scale benchmark only, no prediction inference')
    write_json(output/f'{dataset}_{fraction:g}_seed{seed}.json',record)
    print(f'SCALE {dataset} fraction={fraction} seed={seed} seconds={feature_seconds:.3f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'mechanism_results')
    p.add_argument('--augment',action='store_true')
    p.add_argument('--scale',action='store_true')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--dataset',choices=DATA_FILES,default='collegemsg')
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55])
    args=p.parse_args()
    if args.worker:
        scale_worker(args.dataset,args.fraction,args.seed,args.output);return
    if args.augment:
        augment_panels(args.output)
        select_binned(args.output)
        finalize_manifest(args.output)
    if args.scale:
        output=args.output/'scaling';output.mkdir(parents=True,exist_ok=True)
        for dataset in DATA_FILES:
            for frac in (.1,.25,.5,1.):
                for seed in args.seeds:
                    existing=output/f'{dataset}_{frac:g}_seed{seed}.json'
                    if existing.exists() and json.loads(existing.read_text()).get('cutoff_rule')=='time of the 80th event percentile':continue
                    command=[sys.executable,str(Path(__file__).resolve()),'--worker','--dataset',dataset,
                              '--fraction',str(frac),'--seed',str(seed),'--output',str(output)]
                    completed=subprocess.run(command,capture_output=True,text=True,
                          creationflags=0x08000000 if sys.platform=='win32' else 0)
                    if completed.stdout:print(completed.stdout,end='',flush=True)
                    if completed.returncode:
                        raise RuntimeError(completed.stderr or f'Scaling worker failed: {completed.returncode}')


if __name__=='__main__':main()
