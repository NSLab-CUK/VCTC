"""Resumable real-network CPU experiments with disk-backed sampled training.

Run stages prepare, fit, evaluate, summarize in order. Full test risk sets are
generated in blocks; no all-window dense risk matrix is retained in memory.
"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,os,pickle,sys,time,threading
from collections import defaultdict
from pathlib import Path
import run_experiments as pilot  # dependencies, Windows DLL recovery, env setup
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
from scalable_features import WindowFeatures,FEATURE_NAMES,at

ROOT=Path(__file__).resolve().parent
DATASETS={'college':('CollegeMsg.txt.gz',1.),'email':('email-Eu-core-temporal.txt.gz',1.),
 'mathoverflow':('sx-mathoverflow-a2q.txt.gz',7.)}
MODELS=['A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson']
SEEDS=[11,22,33,44,55]

def resident_bytes():
    """Current process working set; shared caches are included."""
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        info=PMC();info.cb=ctypes.sizeof(info)
        handle=ctypes.windll.kernel32.GetCurrentProcess;handle.restype=wintypes.HANDLE
        get=ctypes.windll.psapi.GetProcessMemoryInfo
        get.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD];get.restype=wintypes.BOOL
        return int(info.WorkingSetSize) if get(handle(),ctypes.byref(info),info.cb) else None
    except (AttributeError,OSError):return None

class MemoryMonitor:
    def __enter__(self):
        self.maximum=resident_bytes() or 0;self.stop=threading.Event()
        def poll():
            while not self.stop.wait(.05):self.maximum=max(self.maximum,resident_bytes() or 0)
        self.thread=threading.Thread(target=poll,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.maximum=max(self.maximum,resident_bytes() or 0);self.stop.set();self.thread.join()

def json_save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')

def npz_save(path,**arrays):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
    temporary.replace(path)

def pickle_save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.part')
    with temporary.open('wb') as f:pickle.dump(value,f)
    temporary.replace(path)

def load_dataset(name):
    filename,H=DATASETS[name]
    path=ROOT/'data'/filename
    events,meta=pilot.load_events(path,86400.)
    meta.update(name=name,H=H,duration=float(np.nextafter(events[-1,2],np.inf)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),path=str(path),
        retained_events=len(events),retained_nodes=len(np.unique(events[:,:2])),n_nodes=int(events[:,:2].max())+1)
    return events,meta

def window_plan(events,H,warmup=None):
    warmup=30*H if warmup is None else warmup
    duration=float(np.nextafter(events[-1,2],np.inf));boundaries=[0,.6*duration,.8*duration,duration]
    result=[]
    for split,lo,hi in zip(('train','validation','test'),boundaries[:-1],boundaries[1:]):
        T=max(lo,warmup)
        while T+H<=hi+1e-10:
            result.append(dict(index=len(result),split=split,T=float(T),H=H))
            T+=H
    return result

def contains(sortedkeys,keys):
    if not len(sortedkeys):return np.zeros(len(keys),bool)
    ix=np.searchsorted(sortedkeys,keys)
    return (ix<len(sortedkeys))&(sortedkeys[np.minimum(ix,len(sortedkeys)-1)]==keys)

def candidate_sha256(pairs,y,state,weight):
    """Canonical cross-environment fingerprint of ordered candidates and labels."""
    digest=hashlib.sha256()
    for name,value,dtype in [('pairs',pairs,'<i8'),('y',y,'i1'),('state',state,'i1'),('weight',weight,'<f8')]:
        array=np.ascontiguousarray(value,dtype=dtype)
        digest.update(name.encode('ascii')+b'\0')
        digest.update(np.asarray(array.shape,dtype='<i8').tobytes())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()

def candidate_context(events,T,H):
    n=int(events[:,:2].max())+1
    history=events[events[:,2]<T]
    nodes=np.unique(history[:,:2]).astype(np.int64)
    hkeys=np.unique(history[:,0].astype(np.int64)*n+history[:,1].astype(np.int64))
    future=events[(events[:,2]>=T)&(events[:,2]<T+H)]
    pospairs=np.unique(future[:,:2].astype(np.int64),axis=0)
    mask=contains(nodes,pospairs[:,0])&contains(nodes,pospairs[:,1])
    outside=int((~mask).sum());pospairs=pospairs[mask]
    pkeys=np.sort(pospairs[:,0]*n+pospairs[:,1])
    return dict(n=n,nodes=nodes,hkeys=hkeys,pkeys=pkeys,positive_pairs=pospairs,outside=outside)

def candidate_blocks(events,T,H,protocol='full',seed=11,negatives=100,block_size=65536):
    ctx=candidate_context(events,T,H);nodes=ctx['nodes'];n=ctx['n'];nn=len(nodes)
    if protocol=='full':
        for start in range(0,nn*nn,block_size):
            indices=np.arange(start,min(start+block_size,nn*nn))
            u,v=nodes[indices//nn],nodes[indices%nn]
            mask=u!=v;pairs=np.column_stack((u[mask],v[mask]));keys=pairs[:,0]*n+pairs[:,1]
            yield dict(pairs=pairs,y=contains(ctx['pkeys'],keys).astype(np.int8),
                state=contains(ctx['hkeys'],keys).astype(np.int8),weight=np.ones(len(pairs),np.float32))
    elif protocol=='sampled':
        hist=set(zip(ctx['hkeys']//n,ctx['hkeys']%n));pos=set(map(tuple,ctx['positive_pairs']))
        pairs,pi=pilot.risk_candidates(nodes,hist,pos,seed,negatives,0)
        order=np.lexsort((pairs[:,1],pairs[:,0]));pairs=pairs[order];pi=pi[order]
        for start in range(0,len(pairs),block_size):
            p=pairs[start:start+block_size];keys=p[:,0]*n+p[:,1]
            yield dict(pairs=p,y=contains(ctx['pkeys'],keys).astype(np.int8),
                state=contains(ctx['hkeys'],keys).astype(np.int8),weight=(1/pi[start:start+block_size]).astype(np.float32))
    else:raise ValueError(protocol)

def sampled_training_candidates(events,T,H,seed,min_negatives=400,negative_ratio=5):
    """Uniform negatives inside each entire risk state; all known-node positives."""
    ctx=candidate_context(events,T,H);nodes=ctx['nodes'];n=ctx['n']
    rng=np.random.default_rng(seed);hkeys=ctx['hkeys'];pkeys=ctx['pkeys']
    positive_states=contains(hkeys,pkeys);keys=list(pkeys);weights=[1.]*len(keys)
    repeat_pool=hkeys[~contains(pkeys,hkeys)]
    first_count=len(nodes)*(len(nodes)-1)-len(hkeys)-int((~positive_states).sum())
    for state,poolsize in ((0,first_count),(1,len(repeat_pool))):
        count=min(poolsize,max(min_negatives,negative_ratio*int((positive_states==state).sum())))
        if count<=0:continue
        if state:
            selected=rng.choice(repeat_pool,count,replace=False)
        else:
            selected=set()
            while len(selected)<count:
                batch=max(1024,2*(count-len(selected)))
                u=rng.choice(nodes,batch);v=rng.choice(nodes,batch);kk=u*n+v
                good=(u!=v)&~contains(hkeys,kk)&~contains(pkeys,kk)
                for k in kk[good]:
                    selected.add(int(k))
                    if len(selected)==count:break
            selected=np.array(sorted(selected),np.int64)
        keys.extend(selected);weights.extend([poolsize/count]*count)
    keys=np.asarray(keys,np.int64);order=np.argsort(keys);keys=keys[order]
    return dict(pairs=np.column_stack((keys//n,keys%n)),y=contains(pkeys,keys).astype(np.int8),
        state=contains(hkeys,keys).astype(np.int8),weight=np.asarray(weights,np.float32)[order])

def kernel_grid(H):
    return [dict(id=f'w{wm}_g{gm:g}',W=wm*H,tau_r=wm*H/2,tau_g=gm*H,
        delta=min(3*gm*H,wm*H)) for wm in (7,30) for gm in (.25,1,4)]

def feature_matrix(X,kappa):
    if kappa==5:return X
    out=X.copy()
    for offset in (0,8):
        q=out[:,17+offset];d=out[:,18+offset]
        out[:,20+offset]=q/(q+kappa)*d/np.sqrt(out[:,16+offset]+1e-6)
        out[:,21+offset]=q/(q+kappa)*d/np.sqrt(out[:,15+offset]+1e-6)
    return out

def inactive_first_mask(features,pairs,state):
    active=(features.in_count+features.out_count)>0
    return (state==0)&~active[pairs[:,0]]&~active[pairs[:,1]]

def shared_block_matrices(features,default_id,pairs,state):
    """Exact first-risk shortcut: inactive endpoints have only reverse_seen."""
    default=features[default_id]
    mask=inactive_first_mask(default,pairs,state)
    if not mask.any():return {gid:f.matrix(pairs) for gid,f in features.items()},mask
    reverse=(at(default.history,pairs[mask,::-1])>0).astype(np.float32)
    matrices={}
    for gid,f in features.items():
        X=np.zeros((len(pairs),len(FEATURE_NAMES)),np.float32)
        if (~mask).any():X[~mask]=f.matrix(pairs[~mask])
        X[mask,10]=reverse
        matrices[gid]=X
    return matrices,mask

def prepare(events,meta,out,args):
    plan=window_plan(events,meta['H']);json_save(out/'plan.json',plan);json_save(out/'metadata.json',meta)
    grids=kernel_grid(meta['H']);logs=[]
    if (out/'feature_timing.csv').exists():
        logs=list(csv.DictReader((out/'feature_timing.csv').open(encoding='utf-8-sig')))
    for w in plan:
        if w['split']=='test':continue
        tick=time.perf_counter();samples={}
        for seed in args.seeds:
            cpath=out/'candidates'/str(seed)/f"{w['index']:04d}.npz"
            cpath.parent.mkdir(parents=True,exist_ok=True)
            if cpath.exists():
                with np.load(cpath) as f:samples[seed]={k:f[k] for k in ('pairs','y','state','weight')}
            else:
                sample=sampled_training_candidates(events,w['T'],w['H'],seed*100000+w['index'],args.train_negatives)
                npz_save(cpath,**sample,T=w['T'],split=w['split']);samples[seed]=sample
        for grid in grids:
            missing=[seed for seed in args.seeds if not (out/'features'/grid['id']/str(seed)/f"{w['index']:04d}.npz").exists()]
            if not missing:continue
            params={k:v for k,v in grid.items() if k!='id'}
            features=WindowFeatures(events,w['T'],H=w['H'],baselines=False,**params)
            for seed in missing:
                sample=samples[seed];path=out/'features'/grid['id']/str(seed)/f"{w['index']:04d}.npz"
                path.parent.mkdir(parents=True,exist_ok=True)
                npz_save(path,X=features.matrix(sample['pairs']),y=sample['y'],state=sample['state'],weight=sample['weight'])
            logs.append(dict(window=w['index'],T=w['T'],grid=grid['id'],**features.audit))
            del features
        print(f"prepare {meta['name']} {w['index']}/{len(plan)} {w['split']} seconds={time.perf_counter()-tick:.2f}",flush=True)
        if logs:pilot.write_csv(out/'feature_timing.csv',logs)
    json_save(out/'prepare_complete.json',dict(completed=True,seeds=args.seeds,grid=grids,train_negatives=args.train_negatives))

def load_split(out,grid,seed,plan,split,state):
    xx=[];yy=[];ww=[]
    for w in plan:
        if w['split']!=split:continue
        with np.load(out/'features'/grid/str(seed)/f"{w['index']:04d}.npz") as f:
            mask=f['state']==state
            xx.append(f['X'][mask]);yy.append(f['y'][mask]);ww.append(f['weight'][mask])
    return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)

def fit(events,meta,out,args):
    plan=window_plan(events,meta['H']);grids=kernel_grid(meta['H'])
    for seed in args.seeds:
      for state in (0,1):
        target=out/'models'/f'seed{seed}_state{state}.pkl';target.parent.mkdir(exist_ok=True)
        if target.exists():continue
        checkpoint=target.with_suffix('.checkpoint.pkl')
        if checkpoint.exists():
            with checkpoint.open('rb') as f:progress=pickle.load(f)
        else:progress={'done':[],'best':{},'selection':[]}
        for grid in grids:
            if grid['id'] in progress['done']:continue
            tick=time.perf_counter()
            X,y,weight=load_split(out,grid['id'],seed,plan,'train',state)
            XV,yv,wv=load_split(out,grid['id'],seed,plan,'validation',state)
            if len(np.unique(y))<2:raise ValueError('Training risk state has fewer than two classes')
            for model in MODELS:
                if model=='A0' and grid['tau_g']!=meta['H']:continue
                cols=pilot.feature_indices(model,state)
                for kappa in ((1,5,20) if model in ('A4','A7_poisson') else (5,)):
                    xx=feature_matrix(X,kappa)[:,cols];xv=feature_matrix(XV,kappa)[:,cols]
                    scaler=StandardScaler().fit(xx,sample_weight=weight)
                    xx=scaler.transform(xx);xv=scaler.transform(xv)
                    # Mean loss with IPW; normalize average weight to preserve
                    # the interpretation of a fixed regularization grid.
                    fitweight=weight/np.mean(weight)
                    regularizers=(3,7) if model=='A6_tree' else ((1.,) if model in ('A4','A7_poisson') and kappa!=5 else (.1,1.))
                    for regularizer in regularizers:
                        start=time.perf_counter()
                        est=HistGradientBoostingClassifier(max_leaf_nodes=regularizer,max_iter=60,learning_rate=.07,
                            l2_regularization=1,min_samples_leaf=30,early_stopping=False,random_state=seed) if model=='A6_tree' else LogisticRegression(C=regularizer,solver='lbfgs',max_iter=250,tol=1e-6,random_state=seed)
                        with MemoryMonitor() as memory:
                            est.fit(xx,y,sample_weight=fitweight)
                            pred=est.predict_proba(xv)[:,1]
                        ap=float(average_precision_score(yv,pred,sample_weight=wv)) if yv.sum() else float('-inf')
                        entry=dict(model=model,seed=seed,state=state,grid=grid['id'],kappa=kappa,regularizer=regularizer,
                            validation_AP=ap,fit_seconds=time.perf_counter()-start,train_rows=len(y),validation_rows=len(yv),
                            sampled_peak_process_rss_bytes=memory.maximum,iterations=int(np.max(est.n_iter_)),
                            reached_iteration_limit=bool(model!='A6_tree' and np.max(est.n_iter_)>=250))
                        progress['selection'].append(entry)
                        if model not in progress['best'] or ap>progress['best'][model]['validation_AP']:
                            progress['best'][model]={**entry,'estimator':est,'scaler':scaler,'columns':cols,'parameters':grid}
            progress['done'].append(grid['id'])
            pickle_save(checkpoint,progress)
            print(f"fit {meta['name']} seed={seed} state={state} grid={grid['id']} seconds={time.perf_counter()-tick:.2f}",flush=True)
            del X,XV;gc.collect()
        pickle_save(target,progress)
        pilot.write_csv(out/'models'/f'selection_seed{seed}_state{state}.csv',progress['selection'])

def ranking_groups(y,pairs):
    source,starts,counts=np.unique(pairs[:,0],return_index=True,return_counts=True)
    positive=np.add.reduceat(y.astype(np.int64),starts) if len(starts) else np.zeros(0,int)
    return [(int(start),int(count),int(pos)) for start,count,pos in zip(starts,counts,positive) if pos],int((positive==0).sum())

def fast_metrics(y,scores,pairs,weights,probability,groups=None):
    """Exact candidate AP/AUC; ranking aggregation by positive source only."""
    positive_weight=float(np.sum(weights[y==1]));negative_weight=float(np.sum(weights[y==0]))
    ap=auc=np.nan
    if positive_weight:
        _,inverse=np.unique(scores,return_inverse=True)
        total=np.bincount(inverse,weights=weights.astype(float))
        pos=np.bincount(inverse,weights=(weights*y).astype(float),minlength=len(total))
        neg=total-pos
        ap=float(np.sum(pos[::-1]/positive_weight*np.cumsum(pos[::-1])/np.cumsum(total[::-1])))
        if negative_weight:auc=float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(positive_weight*negative_weight))
    ece=np.nan
    if probability:
        bins=np.minimum((np.clip(scores,0,1)*10).astype(int),9)
        total=np.bincount(bins,weights=weights.astype(float),minlength=10)
        pred=np.bincount(bins,weights=(weights*scores).astype(float),minlength=10)
        observed=np.bincount(bins,weights=(weights*y).astype(float),minlength=10)
        ece=float(np.abs(pred-observed).sum()/total.sum())
    result={'AP':ap,'ROC_AUC':auc,'Brier':float(np.average((scores-y)**2,weights=weights)) if probability else np.nan,'ECE10':ece}
    eligible,no_positive=ranking_groups(y,pairs) if groups is None else groups
    recall=[];ndcg=[]
    for start,count,positives in eligible:
        rel=y[start:start+count]
        values=scores[start:start+count];targets=pairs[start:start+count,1]
        order=np.lexsort((targets,-values))[:20];hits=rel[order]
        recall.append(hits.sum()/positives)
        ideal=np.sum(1/np.log2(np.arange(2,min(20,positives)+2)))
        ndcg.append(float(hits@(1/np.log2(np.arange(2,len(hits)+2)))/ideal))
    result.update(Recall20=float(np.mean(recall)) if recall else np.nan,NDCG20=float(np.mean(ndcg)) if ndcg else np.nan,
        source_windows_with_positives=len(recall),source_windows_no_positives=no_positive,
        candidates=len(y),positives=int(y.sum()),weighted_prevalence=float(np.average(y,weights=weights)))
    return result

def evaluate(events,meta,out,args):
    plan=window_plan(events,meta['H']);models={};needed={}
    for seed in args.seeds:
        models[seed]={}
        for state in (0,1):
            with (out/'models'/f'seed{seed}_state{state}.pkl').open('rb') as f:models[seed][state]=pickle.load(f)['best']
            for spec in models[seed][state].values():needed[spec['grid']]=spec['parameters']
    # Deterministic standalone baselines use the declared default W=30H, tau_r=W/2.
    default=next(g for g in kernel_grid(meta['H']) if g['W']==30*meta['H'] and g['tau_g']==meta['H'])
    needed[default['id']]=default
    prototype_predictions={}
    prototypes=np.zeros((2,len(FEATURE_NAMES)),np.float32);prototypes[1,10]=1
    for seed in args.seeds:
        prototype_predictions[seed]={}
        for model,spec in models[seed][0].items():
            X=feature_matrix(prototypes,spec['kappa'])[:,spec['columns']]
            prototype_predictions[seed][model]=spec['estimator'].predict_proba(spec['scaler'].transform(X))[:,1]
    for w in plan:
      if w['split']!='test':continue
      protocols=[100,20,500] if meta['name']=='mathoverflow' else [0]
      # Baseline and model candidate scores are evaluated independently for each
      # protocol; 20/100/500 are never mixed in an AP or rank calculation.
      for negatives in protocols:
        protocol='sampled' if negatives else 'full'
        done=out/'test'/f"window{w['index']:04d}_neg{negatives}.csv"
        if done.exists() and done.with_suffix('.json').exists():
            completion=json.loads(done.with_suffix('.json').read_text(encoding='utf-8'))
            if set(args.seeds)<=set(completion.get('completed_seeds',[])):continue
        start=time.perf_counter();features={}
        for gid,grid in needed.items():
            params={k:v for k,v in grid.items() if k!='id'}
            features[gid]=WindowFeatures(events,w['T'],H=w['H'],baselines=gid==default['id'],**params)
        try:
            import advanced_baselines
            advanced_context=advanced_baselines.prepare_window(events,w['T'],w['H'],features[default['id']])
        except ImportError:
            advanced_baselines=None;advanced_context=None
        output=[];cached_baseline_rows=[];full_candidates=None;advanced_names=set();full_feature_cache=None;candidate_hashes={}
        for seed in args.seeds:
            if full_candidates is not None:
                pairs,y,state,weight=full_candidates
            else:
                blocks=list(candidate_blocks(events,w['T'],w['H'],protocol,seed*100000+w['index'],negatives,args.block_size))
                # One window only; never retain all-window dense risk matrices.
                pairs=np.concatenate([b['pairs'] for b in blocks]);y=np.concatenate([b['y'] for b in blocks])
                state=np.concatenate([b['state'] for b in blocks]);weight=np.concatenate([b['weight'] for b in blocks]);del blocks
                if protocol=='full':
                    full_candidates=(pairs,y,state,weight)
                    cache_bytes=len(features)*len(y)*len(FEATURE_NAMES)*4
                    if cache_bytes<=args.full_feature_cache_gb*2**30:
                        full_feature_cache={gid:np.empty((len(y),len(FEATURE_NAMES)),np.float32) for gid in features}
            compute_baselines=protocol!='full' or not cached_baseline_rows
            candidate_hashes[str(seed)]=candidate_sha256(pairs,y,state,weight)
            metric_inputs={}
            for risk,name in ((None,'overall'),(0,'first'),(1,'repeat')):
                mask=np.ones(len(y),bool) if risk is None else state==risk
                if mask.any():
                    yy,pp,ww=y[mask],pairs[mask],weight[mask]
                    metric_inputs[name]=(mask,yy,pp,ww,ranking_groups(yy,pp))
            scorearrays={model:np.empty(len(y),np.float32) for model in MODELS};baselinearrays={};timings=defaultdict(float);method_memory=defaultdict(int)
            for offset in range(0,len(y),args.block_size):
                sl=slice(offset,offset+args.block_size);p=pairs[sl];states=state[sl]
                if full_feature_cache is not None and seed!=args.seeds[0]:
                    matrices={gid:values[sl] for gid,values in full_feature_cache.items()}
                    inactive=inactive_first_mask(features[default['id']],p,states)
                else:
                    matrices,inactive=shared_block_matrices(features,default['id'],p,states)
                    if full_feature_cache is not None:
                        for gid,values in matrices.items():full_feature_cache[gid][sl]=values
                for model in MODELS:
                    tick=time.perf_counter()
                    if inactive.any():
                        reverse=matrices[default['id']][inactive,10].astype(int)
                        scorearrays[model][offset+np.flatnonzero(inactive)]=prototype_predictions[seed][model][reverse]
                    for risk in (0,1):
                        mask=states==risk
                        if risk==0:mask &= ~inactive
                        if not mask.any():continue
                        spec=models[seed][risk][model]
                        X=feature_matrix(matrices[spec['grid']][mask],spec['kappa'])[:,spec['columns']]
                        scorearrays[model][offset+np.flatnonzero(mask)]=spec['estimator'].predict_proba(spec['scaler'].transform(X))[:,1]
                    timings[model]+=time.perf_counter()-tick
                    method_memory[model]=max(method_memory[model],resident_bytes() or 0)
                if compute_baselines:
                    tick=time.perf_counter();scores=features[default['id']].scores(p)
                    for name,seconds in features[default['id']].last_score_times.items():timings[name]+=seconds
                    if advanced_baselines is not None:
                        extra_tick=time.perf_counter();extra=advanced_baselines.score_pairs(advanced_context,p)
                        advanced_names.update(extra)
                        scores.update(extra)
                        timings['advanced_total']+=time.perf_counter()-extra_tick
                    for model,value in scores.items():
                        if model not in baselinearrays:baselinearrays[model]=np.empty(len(y),np.float32)
                        baselinearrays[model][sl]=value
                        method_memory[model]=max(method_memory[model],resident_bytes() or 0)
                    timings['baselines_total']+=time.perf_counter()-tick
            for model,values in {**scorearrays,**baselinearrays}.items():
                for name,(mask,yy,pp,ww,groups) in metric_inputs.items():
                    tick=time.perf_counter();metrics=fast_metrics(yy,values[mask],pp,ww,model in MODELS,groups)
                    row=dict(scenario=meta['name'],seed=seed,T=w['T'],window=w['index'],state=name,model=model,
                        protocol=protocol,negatives=negatives,**metrics,inference_seconds=timings.get(model,np.nan),metric_seconds=time.perf_counter()-tick,
                        max_observed_process_rss_bytes=method_memory[model],reused_deterministic_baseline=False,
                        advanced_combined_seconds=timings.get('advanced_total',np.nan) if model in advanced_names else np.nan)
                    output.append(row)
                    if protocol=='full' and model not in MODELS:cached_baseline_rows.append(row)
            if not compute_baselines:
                for row in cached_baseline_rows:
                    output.append({**row,'seed':seed,'reused_deterministic_baseline':True,'inference_seconds':0.,'metric_seconds':0.})
            if meta['name']=='mathoverflow':
                path=out/'candidates'/str(seed)/f"test_{w['index']:04d}_neg{negatives}.npz";path.parent.mkdir(parents=True,exist_ok=True)
                npz_save(path,pairs=pairs,y=y,state=state,weight=weight,T=w['T'],candidate_sha256=candidate_hashes[str(seed)])
            print(f"evaluate {meta['name']} window={w['index']} negatives={negatives} seed={seed} pairs={len(y)} seconds={time.perf_counter()-start:.1f}",flush=True)
            del pairs,y,state,weight,scorearrays,baselinearrays;gc.collect()
        done.parent.mkdir(exist_ok=True);pilot.write_csv(done,output)
        context=candidate_context(events,w['T'],w['H'])
        positive_stats=features[default['id']].stats(context['positive_pairs'])
        json_save(done.with_suffix('.json'),dict(seconds=time.perf_counter()-start,T=w['T'],completed_seeds=args.seeds,
            topKpolicy_version=advanced_context.get('base3_policy_version',0) if advanced_context is not None else 0,
            candidate_sha256_by_seed=candidate_hashes,
            known_nodes=len(context['nodes']),positive_pairs=len(context['pkeys']),
            default_kernel_two_hop_positive_coverage=float(np.mean(positive_stats['Q']>0)) if len(context['pkeys']) else None,
            advanced_prepare_seconds=advanced_context.get('seconds') if advanced_context is not None else None,
            advanced_audit={'triad':advanced_context['triad'].audit} if advanced_context is not None and 'triad' in advanced_context else None,
            feature_audits={gid:f.audit for gid,f in features.items()},candidate_context={k:v for k,v in candidate_context(events,w['T'],w['H']).items() if k in ('n','outside')}))
        del features,full_feature_cache,full_candidates,metric_inputs;gc.collect()

def summarize(out,args):
    rows=[]
    for path in sorted((out/'test').glob('*.csv')):
        for row in csv.DictReader(path.open(encoding='utf-8-sig')):
            for k in ('seed','window','negatives'):row[k]=int(row[k])
            for k in ('T','AP','ROC_AUC','Brier','Recall20','NDCG20','ECE10'):row[k]=float(row[k])
            rows.append(row)
    if not rows:return
    pilot.write_csv(out/'window_metrics.csv',rows)
    summaries=[];intervals=[]
    for neg in sorted({r['negatives'] for r in rows}):
        selected=[r for r in rows if r['negatives']==neg]
        summary=pilot.summarize(selected)
        for r in summary:
            r['negatives']=neg
            group=[x for x in selected if x['scenario']==r['scenario'] and x['state']==r['state'] and x['model']==r['model']]
            r['eligible_AP_windows']=sum(np.isfinite(x['AP']) for x in group)
            seedmeans=[]
            for seed in sorted({x['seed'] for x in group}):
                vals=[x['ECE10'] for x in group if x['seed']==seed and np.isfinite(x['ECE10'])]
                if vals:seedmeans.append(np.mean(vals))
            r['ECE10_mean']=float(np.mean(seedmeans)) if seedmeans else np.nan
            r['ECE10_seed_sd']=float(np.std(seedmeans,ddof=1)) if len(seedmeans)>1 else np.nan
        summaries.extend(summary)
        config=pilot.Config(bootstrap=args.bootstrap,block_length=3)
        result=pilot.paired_bootstrap(selected,config,independent_sequences=False)
        for r in result:r['negatives']=neg
        intervals.extend(result)
    pilot.write_csv(out/'summary.csv',summaries);pilot.write_csv(out/'paired_bootstrap.csv',intervals)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--stage',choices=['prepare','fit','evaluate','base3_repair','summarize','all'],default='all')
    p.add_argument('--output',type=Path,default=ROOT/'real_results')
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--train-negatives',type=int,default=400)
    p.add_argument('--block-size',type=int,default=65536)
    p.add_argument('--full-feature-cache-gb',type=float,default=2.75,
        help='Upper bound for optional one-window full-candidate feature reuse across seeds; 0 disables')
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args();out=args.output/args.dataset;out.mkdir(parents=True,exist_ok=True)
    events,meta=load_dataset(args.dataset);start=time.perf_counter()
    json_save(out/'protocol.json',dict(dataset=args.dataset,seeds=args.seeds,threads=args.threads,
        train_negatives_minimum_per_state=args.train_negatives,train_negative_positive_ratio=5,
        common_warmup=30*meta['H'],time_kernel_grid=kernel_grid(meta['H']),kappa=[1,5,20],
        candidate_protocol='full test' if args.dataset!='mathoverflow' else '100,20,500 negatives/source/state test',
        training_weights='inverse inclusion, normalized to mean one for fixed regularization scale',
        tuning_budget='at most 24 configurations per risk-state model: 18 kernels/shrinkages at C=1 plus C=0.1 at six kappa=5 kernels; other methods use <=12',
        memory_measurement='fit sampled every 50ms; inference observed at block method boundaries; process RSS includes shared caches; not isolated incremental memory',
        bootstrap='shared real-network calendar time blocks across sampling seeds',python=sys.version,
        feature_names=FEATURE_NAMES,models=MODELS,code_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ('real_suite.py','scalable_features.py')}))
    with threadpool_limits(args.threads):
        if args.stage in ('prepare','all'):prepare(events,meta,out,args)
        if args.stage in ('fit','all'):fit(events,meta,out,args)
        if args.stage in ('evaluate','all'):evaluate(events,meta,out,args)
        if args.stage in ('base3_repair','all'):
            from repair_base3 import run as repair_base3
            repair_report=repair_base3(args.dataset,out)
            if not repair_report.get('completed'):
                raise RuntimeError('Base3 policy repair is incomplete; its detailed report lists missing windows')
        if args.stage in ('summarize','all'):summarize(out,args)
    if args.stage!='base3_repair':
        json_save(out/f'completed_{args.stage}.json',dict(completed=True,elapsed_seconds=time.perf_counter()-start))

if __name__=='__main__':main()
