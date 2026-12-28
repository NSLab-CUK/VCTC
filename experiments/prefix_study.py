"""Calendar-prefix refits, full-risk diagnostics and paired negative-sampling audits."""
from pathlib import Path
import argparse
import csv
import json
import os
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
CORE = HERE / 'core'
if not CORE.exists():
    CORE = HERE.parents[1] / 'simulation'
sys.path.insert(0, str(CORE))
from real_suite import (WindowFeatures, at, candidate_blocks, load_dataset, pilot,
                        sampled_training_candidates, MemoryMonitor)
from threadpoolctl import threadpool_limits
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy import sparse

DRAWS = [11, 22, 33, 44, 55]
# In units of the forecast horizon, counting from the first retained event.
SPLITS = {'email': (range(7,49), range(49,63), range(63,84)),
          'mathoverflow': (range(7,13), range(13,15), range(15,18))}
AUDIT = {'email': [63,70,77], 'mathoverflow': [15,16,17]}
VARIANTS = ['A0','A1','A2','A3','A4','A4_k1','A4_k20','A4_e9','A4_e3',
            'A4_pooled','A4_no_memory','A0_last6','A1_last6','A4_last6']

def weighted_ap(y, scores, weight=None):
    """Threshold-grouped AP, accumulating negative mass at positive score levels."""
    pos = y.astype(bool)
    if not pos.any():
        return np.nan
    values, inverse = np.unique(scores[pos], return_inverse=True)
    positives = np.bincount(inverse, weights=None if weight is None else weight[pos])
    bins = np.searchsorted(values, scores[~pos], side='right')
    counts = np.bincount(bins, weights=None if weight is None else weight[~pos],
                         minlength=len(values)+1)[1:]
    tp = positives[::-1].cumsum()
    total = (positives+counts)[::-1].cumsum()
    return float((positives[::-1] * tp / total).sum() / tp[-1])

def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def design(X, state, name, target):
    model = name.split('_')[0]
    cols = pilot.feature_indices(model, 1 if target is None else target)
    if name == 'A4_no_memory':
        cols = [c for c in cols if c not in (11,12,13)]
    out = X[:,cols].astype(np.float64)
    if name in ('A4_k1','A4_k20','A4_e9','A4_e3'):
        k = {'A4_k1':1.,'A4_k20':20.}.get(name,5.)
        eps = {'A4_e9':1e-9,'A4_e3':1e-3}.get(name,1e-6)
        for j, offset in enumerate((0,8)):
            var,q,res = (X[:,i+offset].astype(float) for i in (16,17,18))
            out[:,-2+j] = q/(q+k)*res/np.sqrt(var+eps)
    if target is None:
        out = np.column_stack((out, state))
    return out

def collect(rows, target, name):
    X,y,s,w = [np.concatenate([r[i] for r in rows]) for i in range(4)]
    mask = np.ones(len(y),bool) if target is None else s==target
    return design(X[mask],s[mask],name,target),y[mask],s[mask],w[mask]

def fit_models(train, valid, variants):
    fits = {}
    selection = []
    for name in variants:
        for target in ([None] if name=='A4_pooled' else [0,1]):
            X,y,_,w = collect(train[-6:] if name.endswith('last6') else train,target,name)
            V,z,vs,vw = collect(valid,target,name)
            scaler = StandardScaler().fit(X,sample_weight=w)
            X=scaler.transform(X)
            best = -np.inf
            for c in (.1,1.):
                lr = LogisticRegression(C=c,max_iter=400,tol=1e-7)
                lr.fit(X,y,sample_weight=w/w.mean())
                coef = lr.coef_[0]/scaler.scale_
                intercept = lr.intercept_[0]-coef@scaler.mean_
                sv=V@coef+intercept
                val = np.nanmean([weighted_ap(z[vs==t],sv[vs==t],vw[vs==t])
                                  for t in np.unique(vs)])
                selection.append(dict(model=name,state=str(target),C=c,validation_AP=val,
                                      training_rows=len(y),iterations=int(lr.n_iter_[0])))
                if val>best:
                    fits[name,target]=coef,intercept
                    best=val
    return fits,selection

def scores(X,state,fits,variants):
    output={}
    for name in variants:
        v=np.empty(len(state))
        for target in ([None] if name=='A4_pooled' else [0,1]):
            mask=slice(None) if target is None else state==target
            coef,offset=fits[name,target]
            v[mask]=design(X[mask],state[mask],name,target)@coef+offset
        output[name]=v
    return output

def sampling_rows(day,source,y,scores):
    names=['A0','A1','A4']
    full={m:weighted_ap(y,scores[m]) for m in names}
    rows=[]
    positive=np.flatnonzero(y)
    negative=np.flatnonzero(y==0)
    groups=np.split(negative,np.flatnonzero(np.diff(source[negative]))+1)
    for seed in DRAWS:
        rng=np.random.default_rng([day,seed])
        draws=[rng.permutation(g)[:500] for g in groups]
        for cap in [20,100,500]:
            ix=np.concatenate([positive]+[g[:cap] for g in draws])
            weight=np.concatenate([np.ones(len(positive))]+[
                np.full(min(cap,len(g)),len(g)/min(cap,len(g))) for g in groups if len(g)])
            # A draw represents every true negative in its source stratum.
            assert np.isclose(weight.sum(),len(y)) and y[ix].sum()==len(positive)
            est={m:weighted_ap(y[ix],scores[m][ix],weight) for m in names}
            rows.append(dict(day=day,seed=seed,cap=cap,n_full=len(y),n_sample=len(ix),
                             n_positive=len(positive),**{'full_'+m:full[m] for m in names},
                             **{'sample_'+m:est[m] for m in names}))
    return rows

def matched(day,y,C,D,activity,Q):
    supported=Q>0
    # Separate zero C, then positive closure in fixed power-of-two bands.
    cb=np.full(len(C),-1000,int)
    cb[C>0]=np.floor(np.log2(C[C>0])).astype(int)
    ab=np.floor(np.log2(1+activity)).astype(int)
    eligible=0
    pos=0
    total=0.
    ncell=0
    for c,a in np.unique(np.column_stack((cb[supported],ab[supported])),axis=0):
        keep=supported&(cb==c)&(ab==a)
        yy,dd=y[keep],D[keep]
        cut=np.median(dd)
        high=dd>cut
        if not high.any() or high.all():
            continue
        eligible+=len(yy)
        pos+=int(yy.sum())
        total+=len(yy)*(yy[high].mean()-yy[~high].mean())
        ncell+=1
    return dict(day=day,cells=ncell,eligible=eligible,positives=pos,
                supported=int(supported.sum()),all_positives=int(y.sum()),
                risk_difference=total/eligible if eligible else np.nan)

def run(dataset, out):
    out.mkdir(parents=True,exist_ok=True)
    tick=time.perf_counter()
    events,meta=load_dataset(dataset)
    H=meta['H']
    train_days,valid_days,test_days=SPLITS[dataset]
    # Limit memory and sparse matrix dimensions using the fixed calendar prefix.
    events=events[events[:,2] < (test_days.stop)*H].copy()
    ids,encoded=np.unique(events[:,:2].astype(int),return_inverse=True)
    events[:,:2]=encoded.reshape(-1,2)
    variants=VARIANTS if dataset=='email' else ['A0','A1','A4']
    def backend(day):
        return WindowFeatures(events,day*H,7*H,3.5*H,H,3*H,H=H,baselines=False)
    cached=[]
    for d in [*train_days,*valid_days]:
        sample=sampled_training_candidates(events,d*H,H,1100000+d)
        b=backend(d)
        cached.append((b.matrix(sample['pairs']),sample['y'],sample['state'],
                       sample['weight'].astype(float)))
    fits,selection=fit_models(cached[:len(train_days)],cached[len(train_days):],variants)
    write_rows(out/'validation.csv',selection)
    del cached
    metrics=[]; coverage=[]; matches=[]; sampled=[]
    for day in test_days:
        b=backend(day)
        mediators=(b.in_count+b.out_count>=100).astype(float)
        high=(b.B@sparse.diags(mediators)@b.B).tocsr()
        parts=[]
        preds={m:[] for m in variants}
        for block in candidate_blocks(events,day*H,H):
            pairs,y,state=block['pairs'],block['y'],block['state']
            X=b.matrix(pairs)
            sc=scores(X,state,fits,variants)
            for m,v in sc.items():
                preds[m].append(v)
            u,v=pairs.T
            activity=b.in_count[u]+b.out_count[u]+b.in_count[v]+b.out_count[v]
            parts.append((u,y,state,X[:,14],X[:,16],X[:,17],X[:,18],activity,at(high,pairs)>0))
        u,y,state,C,V,Q,D,act,hi=[np.concatenate(v) for v in zip(*parts)]
        preds={m:np.concatenate(v) for m,v in preds.items()}
        for s in [0,1]:
            mask=state==s
            n=len(np.unique(events[events[:,2]<day*H,:2]))
            assert len(y)==n*(n-1)
            pos=mask & (y>0)
            coverage.append(dict(day=day,state=s,candidates=int(mask.sum()),positive=int(pos.sum()),
                                 supported=int((mask&(Q>0)).sum()),pos_support=int((pos&(Q>0)).sum()),
                                 pos_raw=int((pos&(C>0)).sum()),pos_raw_nonpos_D=int((pos&(C>0)&(D<=0)).sum()),
                                 zero_V=int((mask&(V==0)).sum()),small_V=int((mask&(V>0)&(V<=1e-6)).sum()),
                                 supported_zero_V=int((mask&(Q>0)&(V==0)).sum())))
            strata={'all':mask}
            if dataset=='email' and s==0:
                strata.update(low_Q=mask&(Q>=1)&(Q<=5),large_Q=mask&(Q>5),
                              high_activity=mask&hi,zero_Q=mask&(Q==0),
                              tiny_V=mask&(V>0)&(V<=1e-6))
            for label,ix in strata.items():
                for m in variants if label=='all' else ['A0','A1','A2','A3','A4','A4_k1','A4_k20','A4_e9','A4_e3']:
                    metrics.append(dict(day=day,state=s,stratum=label,model=m,n=int(ix.sum()),
                                        positives=int(y[ix].sum()),AP=weighted_ap(y[ix],preds[m][ix])))
        first=state==0
        if dataset=='email':
            matches.append(matched(day,y[first],C[first],D[first],act[first],Q[first]))
        if day in AUDIT[dataset]:
            sampled.extend(sampling_rows(day,u[first],y[first],{m:preds[m][first] for m in ['A0','A1','A4']}))
        for filename,rows in [('metrics',metrics),('coverage',coverage),('matching',matches),('sampling',sampled)]:
            write_rows(out/(filename+'.csv'),rows)
        print(dataset,day,'completed',round(time.perf_counter()-tick,1),'s',flush=True)
    return dict(dataset=dataset,source_sha256=meta['sha256'],H=H,days=[list(r) for r in SPLITS[dataset]],
                sample_seeds=DRAWS,n_training_draws=1,elapsed_seconds=time.perf_counter()-tick,
                python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                logical_cpus=os.cpu_count(),platform=platform.platform(),blas_threads=1)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=SPLITS)
    ap.add_argument('--out',type=Path,default=HERE/'results')
    args=ap.parse_args()
    yy=np.array([0,1,0,1,0,1,0])
    vv=np.array([2,2,1,1,1,-2,-3.])
    ww=np.arange(1.,8.)
    assert np.isclose(weighted_ap(yy,vv,ww),average_precision_score(yy,vv,sample_weight=ww))
    with threadpool_limits(limits=1), MemoryMonitor() as monitor:
        record=run(args.dataset,args.out/args.dataset)
    record['sampled_peak_working_set_bytes']=monitor.maximum
    (args.out/args.dataset/'run.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
