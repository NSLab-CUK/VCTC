"""Full-cutoff evaluation of the author-informed 41 x 3 topology RF adapter.

Temporal adaptation: union directions within each of three preceding H windows;
train on the latest six training cutoffs; validate on the entire validation
partition; freeze the selected state-specific RF throughout the test partition.
Test candidate streams and metrics are shared with real_suite.py.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time
import warnings

from mechanism_suite import ROOT,write_json,peak_working_set
import run_experiments  # Windows numerical-DLL compatibility setup
import real_suite as rs
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from topsequential_adapter import Topology41,FEATURES


def topology_models(events,window,H,out):
    path=out/'cache'/f'topology_{window["index"]}.pkl'
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    T=window['T'];known=np.unique(events[events[:,2]<T,:2]).astype(int);models=[]
    for lag in (3,2,1):
        part=events[(events[:,2]>=T-lag*H)&(events[:,2]<T-(lag-1)*H)]
        models.append(Topology41(part[:,:2],known))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as f:pickle.dump(models,f,pickle.HIGHEST_PROTOCOL)
    return models


def matrix(models,pairs):
    X=np.column_stack([model.matrix(pairs) for model in models])
    return np.nan_to_num(X,nan=0.,posinf=0.,neginf=0.).astype(np.float32)


def compressed_pairs(models,pairs):
    """Exact feature equivalence for nodes isolated in all three snapshots.

    These nodes have identical 41-feature endpoint values in every snapshot.
    Reusing their identical feature rows changes neither features nor scores.
    """
    active=np.unique(np.concatenate([m.nodes[m.active] for m in models]))
    known=models[0].nodes
    flag=np.zeros(int(known.max())+1,bool);flag[active]=True
    inactive=known[~flag[known]]
    canonical=np.asarray(pairs,int).copy()
    if len(inactive):canonical[~flag[canonical]]=inactive[0]
    return np.unique(canonical,axis=0,return_inverse=True)


def prepare(events,plan,H,out,seeds):
    train=[w for w in plan if w['split']=='train'][-6:]
    validation=[w for w in plan if w['split']=='validation']
    needed=train+validation
    for window in needed:
        targets=[out/'cache'/f'features_{window["index"]}_{seed}.npz' for seed in seeds]
        if all(p.exists() for p in targets):continue
        models=topology_models(events,window,H,out)
        for seed,path in zip(seeds,targets):
            if path.exists():continue
            c=rs.sampled_training_candidates(events,window['T'],H,seed)
            X=matrix(models,c['pairs'])
            np.savez_compressed(path,X=X,y=c['y'],state=c['state'],weight=c['weight'])
        print(f'PREP {out.name} cutoff={window["index"]} {window["split"]}',flush=True)
    return train,validation


def fit(train,validation,out,seeds):
    fitted={};selection=[]
    for seed in seeds:
        path=out/'cache'/f'models_{seed}.pkl'
        if path.exists():
            with path.open('rb') as f:model,selected=pickle.load(f)
            fitted[seed]=model;selection.extend(selected);continue
        data={}
        for name,windows in [('train',train),('validation',validation)]:
            records=[np.load(out/'cache'/f'features_{w["index"]}_{seed}.npz') for w in windows]
            data[name]={key:np.concatenate([r[key] for r in records]) for key in ('X','y','state','weight')}
        models={};selected=[]
        for state in (0,1):
            a,b=data['train'],data['validation'];ma=a['state']==state;mb=b['state']==state
            X,y,weight=a['X'][ma],a['y'][ma],a['weight'][ma]
            xv,yv,wv=b['X'][mb],b['y'][mb],b['weight'][mb]
            if len(np.unique(y))<2:
                models[state]=float(np.average(y,weights=weight)) if len(y) else 0.;continue
            best=None
            for depth in (6,12):
                for trees in (50,100):
                    started=time.perf_counter()
                    model=RandomForestClassifier(n_estimators=trees,max_depth=depth,min_samples_leaf=5,
                                n_jobs=2,random_state=seed)
                    model.fit(X,y,sample_weight=weight)
                    score=model.predict_proba(xv)[:,1]
                    ap=float(average_precision_score(yv,score,sample_weight=wv)) if yv.sum() else -1.
                    if best is None or ap>best[0]:best=(ap,model,depth,trees)
            models[state]=best[1]
            selected.append(dict(seed=seed,state=state,validation_AP=best[0],max_depth=best[2],
                                 trees=best[3],training_candidates=len(y),training_positives=int(y.sum()),
                                 validation_candidates=len(yv)))
        fitted[seed]=models;selection.extend(selected)
        with path.open('wb') as f:pickle.dump((models,selected),f,pickle.HIGHEST_PROTOCOL)
        print(f'FIT {out.name} seed={seed}',flush=True)
    return fitted,selection


def test_candidate_blocks(events,window,H,protocol,seed,negatives,block_size=131072):
    """Use the main CPU candidate cache or its exact cutoff-specific seed."""
    cache=ROOT/'real_results'/'mathoverflow'/'candidates'/str(seed)/f"test_{window['index']:04d}_neg{negatives}.npz"
    if protocol=='sampled' and cache.exists():
        with np.load(cache) as data:
            arrays={k:data[k].copy() for k in ('pairs','y','state','weight')}
            if not np.isclose(float(data['T']),window['T'],rtol=0,atol=1e-9):
                raise ValueError('Canonical candidate cutoff mismatch')
            actual=rs.candidate_sha256(**arrays)
            if 'candidate_sha256' in data and str(data['candidate_sha256'].item())!=actual:
                raise ValueError('Canonical candidate cache hash mismatch')
        for start in range(0,len(arrays['y']),block_size):
            yield {k:v[start:start+block_size] for k,v in arrays.items()}
    else:
        yield from rs.candidate_blocks(events,window['T'],H,protocol=protocol,
            seed=seed*100000+window['index'],negatives=negatives,block_size=block_size)


def evaluate(events,plan,H,out,seeds,fitted,protocol,max_test=None,negatives=100,topology_out=None):
    all_metrics=[];tests=[w for w in plan if w['split']=='test']
    if max_test is not None:tests=tests[:max_test]
    for window in tests:
        final=out/'windows'/f'{window["index"]}.json'
        if final.exists():
            previous=json.loads(final.read_text())
            if protocol=='sampled' and previous.get('candidate_protocol_version')!=2:
                raise ValueError(f'Noncanonical old sampled result must be archived before resume: {final}')
            all_metrics.extend(previous['metrics']);continue
        started=time.perf_counter();models=topology_models(events,window,H,topology_out or out);records=[];fingerprints={}
        # Full candidates are seed-independent. Sampled MathOverflow streams are
        # separately generated for each seed, exactly as in the main benchmark.
        groups=[seeds] if protocol=='full' else [[seed] for seed in seeds]
        for seedgroup in groups:
            labels=[];states=[];weights=[];pairs=[];scores={seed:[] for seed in seedgroup}
            for c in test_candidate_blocks(events,window,H,protocol,seedgroup[0],negatives):
                unique,inverse=compressed_pairs(models,c['pairs'])
                X=matrix(models,unique)
                for seed in seedgroup:
                    score=np.zeros(len(c['pairs']))
                    for state,model in fitted[seed].items():
                        mask=c['state']==state
                        if mask.any():
                            if isinstance(model,float):score[mask]=model
                            else:
                                model.n_jobs=1
                                relevant=np.unique(inverse[mask]);lookup=np.zeros(len(unique))
                                lookup[relevant]=model.predict_proba(X[relevant])[:,1]
                                score[mask]=lookup[inverse[mask]]
                    scores[seed].append(score)
                labels.append(c['y']);states.append(c['state']);weights.append(c['weight']);pairs.append(c['pairs'])
            y,history,weight,pair=np.concatenate(labels),np.concatenate(states),np.concatenate(weights),np.concatenate(pairs)
            if hasattr(rs,'candidate_sha256'):
                signature=rs.candidate_sha256(pair,y,history,weight)
                for seed in seedgroup:fingerprints[str(seed)]=signature
            for seed in seedgroup:
                score=np.concatenate(scores[seed])
                for state,name in [(None,'overall'),(0,'first'),(1,'repeat')]:
                    mask=np.ones(len(y),bool) if state is None else history==state
                    if not mask.any():continue
                    metric=rs.fast_metrics(y[mask],score[mask],pair[mask],weight[mask],True)
                    records.append(dict(dataset=out.name,seed=seed,model='TopSequential41_q3_u6_RF',T=window['T'],state=name,**metric))
            del y,history,weight,pair,scores
        record=dict(window=window,metrics=records,candidate_sha256=fingerprints,
                    candidate_protocol_version=2,candidate_seed_rule='seed*100000+window_index',
                    candidate_source='main canonical NPZ when present; otherwise exact CPU generator',
                    negatives=negatives if protocol=='sampled' else 0,
                    seconds=time.perf_counter()-started,peak_working_set=peak_working_set())
        # rs.json_save handles legitimate undefined metrics as JSON null.
        final.parent.mkdir(parents=True,exist_ok=True);rs.json_save(final,record)
        all_metrics.extend(records)
        print(f'TEST {out.name} cutoff={window["index"]} seconds={record["seconds"]:.2f}',flush=True)
    return all_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=rs.DATASETS,default=list(rs.DATASETS))
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55])
    p.add_argument('--output',type=Path,default=ROOT/'topsequential_results')
    p.add_argument('--max-test-windows',type=int)
    p.add_argument('--math-negatives',type=int,default=100,choices=[20,100,500])
    args=p.parse_args()
    with threadpool_limits(limits=2):
      for dataset in args.datasets:
        events,meta=rs.load_dataset(dataset);H=rs.DATASETS[dataset][1]
        plan=rs.window_plan(events,H)
        training_out=args.output/dataset
        folder=dataset+f'_neg{args.math_negatives}' if dataset=='mathoverflow' and args.math_negatives!=100 else dataset
        out=args.output/folder;out.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter();train,validation=prepare(events,plan,H,training_out,args.seeds)
        fitted,selections=fit(train,validation,training_out,args.seeds)
        metrics=evaluate(events,plan,H,out,args.seeds,fitted,'sampled' if dataset=='mathoverflow' else 'full',
                         args.max_test_windows,args.math_negatives,training_out)
        rs.json_save(out/'result.json',dict(dataset=meta,model='TopSequential41_q3_u6_RF',features=FEATURES,q=3,u=6,
            candidate_protocol_version=2,candidate_seed_rule='seed*100000+window_index',
            seeds=args.seeds,train_cutoffs=train,validation_cutoffs=validation,test_cutoffs=[w for w in plan if w['split']=='test'],
            max_test_windows=args.max_test_windows,selections=selections,metrics=metrics,seconds=time.perf_counter()-started,
            negatives_per_source_state=args.math_negatives if dataset=='mathoverflow' else None,
            peak_working_set=peak_working_set(),upstream_commit='ef085886e247b001ec4a49ef0f3c829999dc3e0e',
            adaptations=['Direction-union undirected snapshot features for directed candidate labels',
                'Only known nodes at prediction cutoff; isolates retained in normalization',
                'Three preceding H snapshots; latest six training cutoffs; all validation cutoffs; frozen test models',
                'IPW candidate loss in place of author random oversampling',
                'All 41 timed-function features retained; no personalized PageRank (omitted by author timed function)',
                'Full SVD terms use exact algebra; truncated eigenspace includes threshold ties within 32 machine eps',
                'Non-finite features replaced by zero as in author pipeline'],
            code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ('topsequential_adapter.py','run_topsequential.py')}))


if __name__=='__main__':main()
