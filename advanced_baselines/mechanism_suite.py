"""Reproducible auxiliary mechanism experiments on full SNAP event streams.

The main real-data suite and this explicit cutoff-panel protocol are distinct.
Run --help for selectable studies; every output records its candidate protocol.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
if (ROOT/'_deps').exists(): sys.path.insert(0,str(ROOT/'_deps'))
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
from binned_reference import compute_binned_features
from vctc import compute_features


def shuffle_completed_history_blocks(events,T,block_width,seed,window_start=-np.inf,origin=0.):
    """Permute observed timestamps inside complete blocks, never future labels.

    Endpoints remain attached to event positions. Thus each directed edge's
    count and the timestamp multiset are unchanged inside each complete block.
    Incomplete boundary blocks are left unchanged. Repeated events are retained.
    """
    if not np.isfinite(block_width) or block_width<=0:
        raise ValueError('block_width must be finite and positive')
    result=np.asarray(events,float).copy()
    if result.size==0: return result.reshape(-1,3)
    rng=np.random.default_rng(seed)
    ids=np.floor((result[:,2]-origin)/block_width).astype(np.int64)
    starts=origin+ids*block_width
    complete=(result[:,2]<T)&(starts>=window_start)&(starts+block_width<=T)
    for block in np.unique(ids[complete]):
        idx=np.flatnonzero(complete & (ids==block))
        result[idx,2]=rng.permutation(result[idx,2])
    return result[np.argsort(result[:,2],kind='stable')]


def hard_candidate_mask(y,Q):
    """Retain every positive and only historically two-hop-reachable negatives."""
    return (np.asarray(y)==1)|(np.asarray(Q)>0)


def quantile_strata(values,train_values,groups=3):
    """Train-fitted bins; duplicated cutpoints collapse rather than leak labels."""
    finite=np.asarray(train_values)[np.isfinite(train_values)]
    edges=np.unique(np.quantile(finite,np.arange(1,groups)/groups)) if len(finite) else np.array([])
    return np.searchsorted(edges,values,side='right'),edges


def matched_residual_effect(y,residual,closure,activity,weights=None,bins=5):
    """Descriptive within-stratum association, not a causal or predictive test.

    Match on empirical C/activity quantile cells, retain cells with both outcome
    classes, and average the standardized positive-minus-negative residual over
    cells using positive counts. No significance claim follows from this number.
    """
    y=np.asarray(y); residual=np.asarray(residual); closure=np.asarray(closure);activity=np.asarray(activity)
    weights=np.ones(len(y)) if weights is None else np.asarray(weights)
    cbin,ce=quantile_strata(closure,closure,bins)
    abin,ae=quantile_strata(activity,activity,bins)
    records=[]
    for cell in np.unique(cbin*(bins+1)+abin):
        idx=cbin*(bins+1)+abin==cell
        pos=idx&(y==1);neg=idx&(y==0)
        if pos.sum()<2 or neg.sum()<2: continue
        center=np.average(residual[idx],weights=weights[idx])
        scale=np.sqrt(np.average((residual[idx]-center)**2,weights=weights[idx]))
        if scale<=1e-12: continue
        effect=(np.average(residual[pos],weights=weights[pos])-np.average(residual[neg],weights=weights[neg]))/scale
        records.append(dict(cell=int(cell),positives=int(pos.sum()),negatives=int(neg.sum()),
                            positive_weight=float(weights[pos].sum()),standardized_difference=float(effect)))
    overall=np.average([r['standardized_difference'] for r in records],
                       weights=[r['positive_weight'] for r in records]) if records else None
    return dict(standardized_difference=None if overall is None else float(overall),
                matched_cells=len(records),matched_positives=sum(r['positives'] for r in records),
                all_positives=int(y.sum()),closure_edges=ce.tolist(),activity_edges=ae.tolist(),cells=records)


def peak_working_set():
    """Process peak working set in bytes, or null outside the Windows runner."""
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
              ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
               'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        proc=ctypes.windll.kernel32.GetCurrentProcess;proc.restype=wintypes.HANDLE
        call=ctypes.windll.psapi.GetProcessMemoryInfo
        call.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
        call.restype=wintypes.BOOL
        pmc=PMC();pmc.cb=ctypes.sizeof(pmc)
        return int(pmc.PeakWorkingSetSize) if call(proc(),ctypes.byref(pmc),pmc.cb) else None
    except (AttributeError,OSError): return None


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def numeric_default(v):
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,np.ndarray):return v.tolist()
        raise TypeError(f'Unsupported JSON value {type(v)}')
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=numeric_default),encoding='utf-8')


DATA_FILES={'collegemsg':'CollegeMsg.txt.gz','email':'email-Eu-core-temporal.txt.gz',
            'mathoverflow':'sx-mathoverflow-a2q.txt.gz'}


def load_raw_dataset(name):
    path=ROOT/'data'/DATA_FILES[name]
    events=np.loadtxt(path,comments='#',dtype=float)
    selfloops=int(np.sum(events[:,0]==events[:,1]))
    events=events[events[:,0]!=events[:,1]]
    ids,inverse=np.unique(events[:,:2],return_inverse=True)
    events[:,:2]=inverse.reshape(-1,2)
    events[:,2]=(events[:,2]-events[:,2].min())/86400.
    events=events[np.argsort(events[:,2],kind='stable')]
    return events,dict(dataset=name,events=len(events),nodes=len(ids),removed_selfloops=selfloops,
        duration_days=float(events[-1,2]),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        time_unit='days since first retained event',duplicates='retained')


def cutoff_panel(duration,H,W,counts=(8,3,4)):
    boundaries=[0.,.6*duration,.8*duration,duration]
    result=[]
    for split,lo,hi,count in zip(('train','validation','test'),boundaries[:-1],boundaries[1:],counts):
        eligible=np.arange(max(W,lo),hi-H+1e-9,H)
        if len(eligible):
            chosen=np.unique(np.linspace(0,len(eligible)-1,min(count,len(eligible))).round().astype(int))
            for idx in chosen: result.append(dict(split=split,T=float(eligible[idx]),H=float(H)))
    return result


def panel_candidates(events,T,H,seed,negative_budget=5000):
    """All known-node positives plus uniform negatives within each history state.

    This auxiliary panel protocol samples globally by risk state, unlike the
    main benchmark's full candidates or per-source MathOverflow negatives.
    Inclusion probabilities exactly count the finite known-node risk sets.
    """
    rng=np.random.default_rng(seed)
    hist=events[events[:,2]<T]
    nodes=np.unique(hist[:,:2]).astype(int)
    known=set(map(int,nodes))
    seen=set(map(tuple,hist[:,:2].astype(int)))
    future=events[(events[:,2]>=T)&(events[:,2]<T+H)]
    pos={tuple(map(int,e[:2])) for e in future if int(e[0]) in known and int(e[1]) in known}
    rows=[];ys=[];states=[];weights=[]
    for state in (0,1):
        positives=sorted(p for p in pos if (p in seen)==bool(state))
        total_risk=len(seen) if state else len(nodes)*(len(nodes)-1)-len(seen)
        available=total_risk-len(positives)
        k=min(negative_budget,available)
        if state:
            eligible=sorted(seen-pos)
            negatives=[eligible[i] for i in rng.choice(len(eligible),k,replace=False)] if k else []
        else:
            chosen=set()
            while len(chosen)<k:
                a,b=rng.choice(nodes,2,replace=False)
                pair=(int(a),int(b))
                if pair not in seen and pair not in pos: chosen.add(pair)
            negatives=sorted(chosen)
        rows.extend(positives);ys.extend([1]*len(positives));states.extend([state]*len(positives));weights.extend([1.]*len(positives))
        rows.extend(negatives);ys.extend([0]*k);states.extend([state]*k);weights.extend([available/k]*k if k else [])
    return dict(pairs=np.array(rows,dtype=int).reshape(-1,2),y=np.array(ys,dtype=np.int8),
                state=np.array(states,dtype=np.int8),weight=np.array(weights),
                known_nodes=len(nodes),known_positives=len(pos),outside_known=len(set(map(tuple,future[:,:2].astype(int)))-pos))


def panel_features(events,T,H,W,tau_g,kappa,pairs,shuffle_seed=None,bin_width=None):
    """Use the shared exact sparse backend when installed; core fallback is exact."""
    tau_r=W/2;delta=min(3*tau_g,W)
    local_events=events
    if shuffle_seed is not None:
        local_events=shuffle_completed_history_blocks(events,T,H,shuffle_seed,T-W)
    started=time.perf_counter()
    try:
        from scalable_features import WindowFeatures
    except ImportError:
        WindowFeatures=None
    if WindowFeatures is not None:
        backend=WindowFeatures(local_events,T,W,tau_r,tau_g,delta,H,baselines=False)
        X=np.asarray(backend.matrix(pairs,kappa=kappa),dtype=float)
        base=None
        if shuffle_seed is not None:
            original_backend=WindowFeatures(events,T,W,tau_r,tau_g,delta,H,baselines=False)
            X[:,:14]=original_backend.matrix(pairs,kappa=kappa)[:,:14]
    else:
        # Core fallback also makes this study independently runnable on small data.
        f=compute_features(local_events,T,W,tau_r,tau_g,delta,kappa)
        history=events[events[:,2]<T];local=history[history[:,2]>=T-W]
        from collections import Counter
        hist_count=Counter(map(tuple,history[:,:2].astype(int)))
        out=Counter(local[:,0].astype(int));inc=Counter(local[:,1].astype(int))
        memory=defaultdict(float);last={}
        for u,v,t in history:
            key=(int(u),int(v));memory[key]+=np.exp(-(T-t)/H);last[key]=t
        X=np.zeros((len(pairs),30))
        for i,(u,v) in enumerate(pairs):
            a,b=f.get((u,v),{}),f.get((v,u),{})
            structure=[]
            for d in (a,b):structure.extend([d.get('CN',0),d.get('RA',0),np.log1p(d.get('Q',0))])
            X[i,:14]=structure+[np.log1p(out[u]),np.log1p(inc[u]),np.log1p(out[v]),np.log1p(inc[v]),
                  float((v,u) in hist_count),np.log1p(hist_count[u,v]),memory[u,v],
                  np.exp(-(T-last[u,v])/H) if (u,v) in last else 0.]
            for offset,d in [(14,a),(22,b)]:
                c,mu,var,q=(d.get(k,0.) for k in ('C','mu','V','Q'))
                residual=c-mu
                X[i,offset:offset+8]=[c,mu,var,q,residual,residual/np.sqrt(var+1e-6),
                   q/(q+kappa)*residual/np.sqrt(var+1e-6),q/(q+kappa)*residual/np.sqrt(mu+1e-6)]
        base=f
    if bin_width is not None:
        candidates=set(map(tuple,pairs))|{(int(v),int(u)) for u,v in pairs}
        if base is None:
            base={}
            precise_forward=backend.stats(pairs,kappa=kappa)
            precise_reverse=backend.stats(pairs[:,::-1],kappa=kappa)
            for i,(u,v) in enumerate(pairs):
                for pair,stats in [((int(u),int(v)),precise_forward),((int(v),int(u)),precise_reverse)]:
                    if stats['Q'][i]>0:
                        base[pair]={'C':float(stats['C'][i]),'Q':float(stats['Q'][i])}
        f=compute_binned_features(local_events,T,W,tau_r,tau_g,delta,bin_width,
                                  kappa=kappa,base_features=base,candidates=candidates)
        for i,(u,v) in enumerate(pairs):
            for pair,offset in [((int(u),int(v)),14),((int(v),int(u)),22)]:
                d=f.get(pair,{})
                c,mu,var,q=(d.get(k,0.) for k in ('C','mu','V','Q'))
                residual=c-mu
                X[i,offset:offset+8]=[c,mu,var,q,residual,residual/np.sqrt(var+1e-6),
                   q/(q+kappa)*residual/np.sqrt(var+1e-6),q/(q+kappa)*residual/np.sqrt(mu+1e-6)]
    return X.astype(np.float32),time.perf_counter()-started


def fit_panel(windows,methods=('A0','A1','A4','A5'),train_fraction=1.,seed=0):
    """Frozen state-specific LR, two validation settings, IPW standardized data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
    from threadpoolctl import threadpool_limits
    outputs=[];predictions={};selections=[]
    # Importing the pilot installs its Windows DLL path compatibility workaround.
    import run_experiments
    train=[w for w in windows if w['split']=='train']
    valid=[w for w in windows if w['split']=='validation']
    tests=[w for w in windows if w['split']=='test']
    with threadpool_limits(limits=2):
      for method in methods:
        fitted={}
        for state in (0,1):
            cols=run_experiments.feature_indices(method,state)
            def collect(items):
                mask=[w['state']==state for w in items]
                return (np.concatenate([w['X'][m][:,cols] for w,m in zip(items,mask)]),
                        np.concatenate([w['y'][m] for w,m in zip(items,mask)]),
                        np.concatenate([w['weight'][m] for w,m in zip(items,mask)]))
            x,y,weight=collect(train);xv,yv,wv=collect(valid)
            if train_fraction<1 and len(y):
                # Uniform subsampling across the complete training period,
                # stratified by outcome; use the same rows for every method.
                rng=np.random.default_rng(seed+state*10007)
                indices=[];sampling=[]
                for outcome in (0,1):
                    pool=np.flatnonzero(y==outcome)
                    k=min(len(pool),max(1,int(np.ceil(len(pool)*train_fraction))))
                    if k:
                        indices.extend(rng.choice(pool,k,replace=False));sampling.extend([k/len(pool)]*k)
                indices=np.asarray(indices,int)
                x,y,weight=x[indices],y[indices],weight[indices]/np.asarray(sampling)
            if not len(y) or len(np.unique(y))<2:
                fitted[state]=(None,float(np.average(y,weights=weight)) if len(y) else 0.,cols)
                continue
            scaler=StandardScaler().fit(x,sample_weight=weight)
            x=scaler.transform(x);xv=scaler.transform(xv) if len(xv) else xv
            best=None
            for C in (.1,1.):
                model=LogisticRegression(C=C,max_iter=400,tol=1e-6,solver='lbfgs')
                model.fit(x,y,sample_weight=weight)
                ap=average_precision_score(yv,model.predict_proba(xv)[:,1],sample_weight=wv) if yv.sum() else -1.
                if best is None or ap>best[0]:best=(ap,C,model)
            fitted[state]=(scaler,best[2],cols)
            selections.append(dict(method=method,state=state,C=best[1],validation_AP=float(best[0])))
        for wi,w in enumerate(tests):
            score=np.zeros(len(w['y']))
            for state,(scaler,model,cols) in fitted.items():
                mask=w['state']==state
                if mask.any():score[mask]=model if scaler is None else model.predict_proba(scaler.transform(w['X'][mask][:,cols]))[:,1]
            predictions[(method,wi)]=score
            masks={'overall':np.ones(len(score),bool),'first':w['state']==0,'repeat':w['state']==1,
                   'hard':hard_candidate_mask(w['y'],w['X'][:,17])}
            for name,mask in masks.items():
                ym,sm,wm=w['y'][mask],score[mask],w['weight'][mask]
                if not len(ym):continue
                outputs.append(dict(T=w['T'],method=method,stratum=name,candidates=int(mask.sum()),
                    positives=int(ym.sum()),AP=float(average_precision_score(ym,sm,sample_weight=wm)) if ym.sum() else None,
                    AUC=float(roc_auc_score(ym,sm,sample_weight=wm)) if 0<ym.sum()<len(ym) else None,
                    Brier=float(brier_score_loss(ym,sm,sample_weight=wm))))
    return outputs,predictions,selections


def run_panel(events,meta,args,H,W,tau_g,kappa,seed,variant,bin_width=None,train_fraction=1.):
    out=args.output/meta['dataset']/variant/f'seed{seed}'
    finished=out/'result.json'
    if finished.exists() and not args.force:
        print(f'SKIP {meta["dataset"]} {variant} {seed}',flush=True)
        return
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();windows=[];audits=[]
    # Use common cutoff panels across W/tau/kappa variants. If 30H does not
    # leave a training label (e.g. CollegeMsg H=7), use 7H and record it.
    common_warmup=30*H if 31*H<=.6*meta['duration_days'] else 7*H
    plan=cutoff_panel(meta['duration_days'],H,max(W,common_warmup),tuple(args.panel))
    for wi,window in enumerate(plan):
        c=panel_candidates(events,window['T'],H,seed+wi*100003,args.negatives)
        X,seconds=panel_features(events,window['T'],H,W,tau_g,kappa,c['pairs'],
               shuffle_seed=seed+wi*100003 if variant=='A8_shuffle' else None,bin_width=bin_width)
        c.update(window);c['X']=X;windows.append(c)
        audits.append(dict(**window,feature_seconds=seconds,candidates=len(c['y']),positives=int(c['y'].sum()),
                            known_nodes=c['known_nodes'],outside_known=c['outside_known'],
                            nondegenerate=int(np.count_nonzero(X[:,16]>1e-12)),supported=int(np.count_nonzero(X[:,17]>0)),
                            positive_twohop_coverage=float(np.mean(X[c['y']==1,17]>0)) if c['y'].sum() else None))
        if peak_working_set() and peak_working_set()>3*1024**3:
            raise MemoryError('Mechanism process exceeded the 3 GiB working-set budget')
    rows,predictions,selection=fit_panel(windows,train_fraction=train_fraction,seed=seed)
    tests=[w for w in windows if w['split']=='test'];strata=[];matching=[]
    from sklearn.metrics import average_precision_score
    training=[w for w in windows if w['split']=='train']
    trainQ=np.concatenate([w['X'][:,17] for w in training])
    trainactivity=np.concatenate([w['X'][:,6:10].sum(axis=1) for w in training])
    for wi,w in enumerate(tests):
        quantiles,edges=quantile_strata(w['X'][:,17],trainQ)
        activity,ae=quantile_strata(w['X'][:,6:10].sum(axis=1),trainactivity)
        strata_masks={f'Q_bin{i}':quantiles==i for i in np.unique(quantiles)}
        strata_masks.update({f'activity_bin{i}':activity==i for i in np.unique(activity)})
        strata_masks.update(degenerate=w['X'][:,16]<=1e-12,nondegenerate=w['X'][:,16]>1e-12)
        for model in ('A0','A1','A4','A5'):
            for name,mask in strata_masks.items():
                if mask.sum():strata.append(dict(T=w['T'],method=model,stratum=name,candidates=int(mask.sum()),
                    positives=int(w['y'][mask].sum()),AP=float(average_precision_score(w['y'][mask],predictions[model,wi][mask],
                    sample_weight=w['weight'][mask])) if w['y'][mask].sum() else None))
        for state in (0,1):
            mask=w['state']==state
            match=matched_residual_effect(w['y'][mask],w['X'][mask,18],w['X'][mask,14],
                                          w['X'][mask,6:10].sum(axis=1),w['weight'][mask])
            matching.append(dict(T=w['T'],state=state,**match))
        np.savez_compressed(out/f'test_{wi}.npz',pairs=w['pairs'],y=w['y'],state=w['state'],weight=w['weight'],
              C=w['X'][:,14],mu=w['X'][:,15],V=w['X'][:,16],Q=w['X'][:,17],activity=w['X'][:,6:10].sum(axis=1),
              **{method:predictions[method,wi] for method in ('A0','A1','A4','A5')})
    write_json(finished,dict(dataset=meta,variant=variant,seed=seed,H=H,W=W,tau_g=tau_g,kappa=kappa,
        bin_width=bin_width,train_fraction=train_fraction,protocol='auxiliary fixed-cutoff panel; all known-node positives; globally uniform sampled negatives per history state',
        common_warmup=common_warmup,
        training_fraction_protocol='uniform outcome-stratified subsampling over complete training period; inverse additional inclusion weights',
        negative_budget_per_state=args.negatives,plan=plan,window_audit=audits,metrics=rows,strata=strata,
        matching=matching,selections=selection,seconds=time.perf_counter()-started,peak_working_set=peak_working_set(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(f'DONE {meta["dataset"]} {variant} seed={seed} seconds={time.perf_counter()-started:.2f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',nargs='+',choices=DATA_FILES,default=list(DATA_FILES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55])
    parser.add_argument('--studies',nargs='+',choices=['baseline','shuffle','binned','sensitivity','training'],default=['baseline'])
    parser.add_argument('--panel',nargs=3,type=int,default=[8,3,4],metavar=('TRAIN','VALID','TEST'))
    parser.add_argument('--negatives',type=int,default=5000)
    parser.add_argument('--output',type=Path,default=ROOT/'mechanism_results')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    for dataset in args.datasets:
        events,meta=load_raw_dataset(dataset)
        H=7. if dataset=='mathoverflow' else 1.
        cases=[]
        if 'baseline' in args.studies:cases.append(('baseline',H,7*H,H,5.,None,1.))
        if 'shuffle' in args.studies:cases.append(('A8_shuffle',H,7*H,H,5.,None,1.))
        if 'binned' in args.studies:
            for width in (H,3*H):cases.append((f'binned_{width:g}',H,7*H,H,5.,width,1.))
        if 'sensitivity' in args.studies:
            cases.extend([('W30H',H,30*H,H,5.,None,1.),('tau_quarter',H,7*H,H/4,5.,None,1.),
                          ('tau_four',H,7*H,H*4,5.,None,1.),('kappa1',H,7*H,H,1.,None,1.),
                          ('kappa20',H,7*H,H,20.,None,1.)])
            if dataset=='collegemsg':
                for h in (3.,7.):cases.append((f'H{h:g}',h,7*h,h,5.,None,1.))
        if 'training' in args.studies:
            for frac in (.25,.5):cases.append((f'train_{frac:g}',H,7*H,H,5.,None,frac))
        for variant,h,w,tg,k,b,frac in cases:
            for seed in args.seeds:
                run_panel(events,meta,args,h,w,tg,k,seed,variant,b,frac)


if __name__=='__main__':main()
