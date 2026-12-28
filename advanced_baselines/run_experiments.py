"""Reproducible fixed-window VCTC pilot; see README.md for limits and commands."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT / '_deps').is_dir():
    sys.path.insert(0, str(ROOT / '_deps'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib_cache'))
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from vctc import compute_features

# Some Windows hosts expose replacement characters in DLL snapshot paths.
# Recover only already loaded numerical DLLs from this local dependency folder.
if os.name == 'nt' and (ROOT / '_deps').is_dir():
    from threadpoolctl import ThreadpoolController
    _original_controller = ThreadpoolController._make_controller_from_path
    def _controller_with_unicode_path(self, filepath):
        if not Path(filepath).exists():
            for folder in ('numpy.libs', 'scipy.libs', 'sklearn/.libs'):
                candidate = ROOT / '_deps' / folder / Path(filepath).name
                if candidate.is_file():
                    filepath = str(candidate); break
        return _original_controller(self, filepath)
    ThreadpoolController._make_controller_from_path = _controller_with_unicode_path


@dataclass
class Config:
    nodes: int = 32
    duration: float = 90.0
    events_per_day: float = 10.0
    H: float = 1.0
    W: float = 7.0
    tau_r: float = 3.5
    tau_g: float = 1.0
    delta: float = 3.0
    kappa: float = 5.0
    eps: float = 1e-6
    negatives: int = 0
    max_full_pairs: int = 2000000
    bootstrap: int = 1000
    block_length: int = 3


def dump_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def generate_events(cfg, seed, scenario):
    """Closure is driven by raw time-respecting paths, never by a VCTC score."""
    rng = np.random.default_rng(seed)
    n = cfg.nodes
    sender = rng.lognormal(0, .65, n); sender /= sender.sum()
    receiver = rng.lognormal(0, .65, n)
    group = np.arange(n) % 3
    events = []
    for day in range(int(cfg.duration)):
        times = np.sort(day + rng.random(rng.poisson(cfg.events_per_day)))
        for t in times:
            draw = rng.random()
            chosen = None
            if draw < .25 and events:
                e = events[int(rng.integers(max(0, len(events)-100), len(events)))]
                chosen = (e[0], e[1])
            elif draw < .60 and scenario == 'closure' and events:
                recent = [e for e in events if t - 4 < e[2] < t]
                paths = [(a[0], b[1]) for b in recent for a in recent
                         if a[1] == b[0] and a[0] != b[1] and 0 < b[2]-a[2] <= 3]
                if paths:
                    chosen = paths[int(rng.integers(len(paths)))]
            if chosen is None:
                u = int(rng.choice(n, p=sender))
                probs = receiver * np.where(group == group[u], 2.5, 1.0)
                probs[u] = 0; probs /= probs.sum()
                chosen = (u, int(rng.choice(n, p=probs)))
            events.append((*chosen, float(t)))
    return np.asarray(events, dtype=float)


def load_events(path, time_scale):
    """SNAP whitespace or headered CSV src,dst,time; repeated events retained."""
    if not np.isfinite(time_scale) or time_scale <= 0:
        raise ValueError('time_scale must be finite and positive')
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == '.gz' else open
    records = []
    with opener(path, 'rt', encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            fields = line.replace(',', ' ').split()
            if fields[:3] in (['src', 'dst', 'time'], ['source', 'target', 'timestamp']):
                continue
            if len(fields) < 3:
                raise ValueError('Each event requires src,dst,time')
            timestamp=float(fields[2])/time_scale
            if not np.isfinite(timestamp):
                raise ValueError('Event timestamps must be finite')
            records.append((fields[0], fields[1], timestamp))
    labels = sorted({r[0] for r in records} | {r[1] for r in records})
    mapping = {label: i for i, label in enumerate(labels)}
    removed = sum(u == v for u, v, _ in records)
    events = np.array([(mapping[u], mapping[v], t) for u, v, t in records if u != v], float)
    if len(events) == 0:
        raise ValueError('Input contains no non-self-loop events')
    events = events[np.argsort(events[:, 2], kind='stable')]
    origin = float(events[0, 2]); events[:, 2] -= origin
    return events, {'raw_rows': len(records), 'self_loops_removed': removed,
                    'duplicate_policy': 'retain all repeated records; no unverified deduplication',
                    'time_origin_after_scaling': origin, 'node_mapping': mapping}


def risk_candidates(nodes, hist_pairs, positive, seed, negatives, max_full_pairs):
    """All positives; per-source AND per-state simple random negative sample."""
    rng = np.random.default_rng(seed)
    node_set = set(nodes)
    positive = {e for e in positive if e[0] in node_set and e[1] in node_set}
    if negatives <= 0:
        if len(nodes)*(len(nodes)-1) > max_full_pairs:
            raise ValueError('Full risk set exceeds --max-full-pairs; select --negatives 100 or increase limit consciously.')
        pairs = [(u, v) for u in nodes for v in nodes if u != v]
        return np.asarray(pairs, int).reshape(-1,2), np.ones(len(pairs))
    past = defaultdict(set); future = defaultdict(set)
    for u, v in hist_pairs: past[u].add(v)
    for u, v in positive: future[u].add(v)
    pairs, inclusion = [], []
    for u in nodes:
        for v in sorted(future[u]):
            pairs.append((u,v)); inclusion.append(1.)
        repeat_neg = sorted(past[u] - future[u])
        k = min(negatives, len(repeat_neg))
        if k:
            take = rng.choice(len(repeat_neg), k, replace=False)
            for i in take: pairs.append((u, repeat_neg[i])); inclusion.append(k/len(repeat_neg))
        forbidden = past[u] | future[u] | {u}
        available = len(nodes) - len(forbidden)
        k = min(negatives, available)
        if k:
            if available < 2*k:
                pool = sorted(node_set - forbidden)
                selected = rng.choice(pool, k, replace=False).tolist()
            else:
                selected_set = set()
                while len(selected_set) < k:
                    v = int(nodes[int(rng.integers(len(nodes)))])
                    if v not in forbidden: selected_set.add(v)
                selected = sorted(selected_set)
            for v in selected: pairs.append((u,v)); inclusion.append(k/available)
    return np.asarray(pairs, int).reshape(-1,2), np.asarray(inclusion)


BASE_NAMES = ['CN', 'RA', 'logQ', 'reverse_CN', 'reverse_RA', 'reverse_logQ',
              'log_out_u', 'log_in_u', 'log_out_v', 'log_in_v', 'reverse_seen',
              'log_history_count', 'memory', 'recency']
EXTRA_NAMES = ['C', 'mu', 'V', 'Q', 'D', 'unshrunk', 'Z', 'poisson_Z',
               'reverse_C', 'reverse_mu', 'reverse_V', 'reverse_Q', 'reverse_D',
               'reverse_unshrunk', 'reverse_Z', 'reverse_poisson_Z']
FEATURE_NAMES = BASE_NAMES + EXTRA_NAMES


def build_windows(events, cfg, seed, warmup=None):
    """Features use t<T; frozen directed history state; labels [T,T+H)."""
    windows, audit = [], []
    boundaries = [0, .6*cfg.duration, .8*cfg.duration, cfg.duration]
    event_lookup = defaultdict(list)
    for u,v,t in events: event_lookup[int(u),int(v)].append(t)
    for part, lo, hi in zip(('train','validation','test'), boundaries[:-1], boundaries[1:]):
        start = max(cfg.W, lo, cfg.W if warmup is None else warmup)
        T = start
        while T + cfg.H <= hi + 1e-10:
            tick = time.perf_counter()
            history = events[events[:,2] < T]
            local = history[history[:,2] >= T-cfg.W]
            nodes = np.unique(history[:,:2]).astype(int)
            hist_count = Counter((int(u),int(v)) for u,v,_ in history)
            future = events[(events[:,2] >= T) & (events[:,2] < T+cfg.H)]
            positives = {(int(u),int(v)) for u,v,_ in future}
            known = set(nodes)
            known_pos = {p for p in positives if p[0] in known and p[1] in known}
            pairs, inclusion = risk_candidates(nodes, hist_count, positives,
                seed*100000+int(round(T/cfg.H)), cfg.negatives, cfg.max_full_pairs)
            f = compute_features(events, T=T, W=cfg.W, tau_r=cfg.tau_r,
                tau_g=cfg.tau_g, delta=cfg.delta, kappa=cfg.kappa, eps=cfg.eps)
            out = Counter(int(u) for u,_,_ in local); inc = Counter(int(v) for _,v,_ in local)
            memory = defaultdict(float); last = {}
            for u,v,t in history:
                pair = int(u),int(v)
                memory[pair] += float(np.exp(-(T-t)/cfg.H))
                last[pair] = t
            X = np.zeros((len(pairs), len(FEATURE_NAMES)))
            y = np.array([tuple(pair) in known_pos for pair in pairs], int)
            state = np.array([tuple(pair) in hist_count for pair in pairs], int)
            for i,(u,v) in enumerate(pairs):
                a, b = f.get((u,v), {}), f.get((v,u), {})
                structure = []
                for d in (a,b): structure.extend([d.get('CN',0),d.get('RA',0),np.log1p(d.get('Q',0))])
                X[i,:14] = structure + [np.log1p(out[u]),np.log1p(inc[u]),np.log1p(out[v]),np.log1p(inc[v]),
                    float((v,u) in hist_count),np.log1p(hist_count[u,v]),memory[u,v],
                    np.exp(-(T-last[u,v])/cfg.H) if (u,v) in last else 0.]
                extras=[]
                for d in (a,b):
                    c,mu,var,q = (d.get(k,0.) for k in ('C','mu','V','Q'))
                    residual = c-mu
                    extras.extend([c,mu,var,q,residual,residual/np.sqrt(var+cfg.eps),
                        q/(q+cfg.kappa)*residual/np.sqrt(var+cfg.eps),
                        q/(q+cfg.kappa)*residual/np.sqrt(mu+cfg.eps)])
                X[i,14:] = extras
            seconds = time.perf_counter()-tick
            windows.append({'part':part,'T':T,'pairs':pairs,'X':X,'y':y,'state':state,'weight':1/inclusion})
            supported = sum(f.get(p,{}).get('Q',0)>0 for p in known_pos)
            audit.append({'part':part,'T':T,'known_nodes':len(nodes),'candidates':len(pairs),
                'positive_pairs':len(known_pos),'outside_known_nodes':len(positives-known_pos),
                'first_positives':sum(p not in hist_count for p in known_pos),
                'repeat_positives':sum(p in hist_count for p in known_pos),
                'two_hop_positive_coverage':supported/len(known_pos) if known_pos else float('nan'),
                'nondegenerate_candidates':int(np.count_nonzero(X[:,16]>1e-12)),
                'feature_seconds':seconds})
            T += cfg.H
    if not all(any(w['part']==p for w in windows) for p in ('train','validation','test')):
        raise ValueError('Insufficient duration for warm-up and nonempty train/validation/test windows')
    return windows, audit


def feature_indices(model, state):
    base = list(range(14))
    if state == 0: base = base[:11]
    columns = {'A0':[], 'A1':[0], 'A2':[4], 'A3':[5], 'A4':[6],
               'A5':[0,1], 'A6':[0,1,2,3], 'A6_tree':[0,1,2,3], 'A7_poisson':[7]}
    return base + [14+j+offset for offset in (0,8) for j in columns[model]]


def metric_values(y, score, pairs, weight, probability=False, k=20):
    pos = int(y.sum())
    vals = {'AP':average_precision_score(y,score,sample_weight=weight) if pos else float('nan'),
        'ROC_AUC':roc_auc_score(y,score,sample_weight=weight) if 0<pos<len(y) else float('nan'),
        'Brier':brier_score_loss(y,score,sample_weight=weight) if probability else float('nan')}
    recall, ndcg = [], []; no_pos=0
    for source in np.unique(pairs[:,0]):
        idx = np.flatnonzero(pairs[:,0]==source)
        positives = int(y[idx].sum())
        if not positives: no_pos+=1; continue
        # Deterministic node-ID tie-breaking is shared by all methods.
        order = np.lexsort((pairs[idx,1],-score[idx]))[:k]
        rel = y[idx][order]
        recall.append(float(rel.sum()/positives))
        discount = 1/np.log2(np.arange(2,len(rel)+2))
        ideal = np.sum(1/np.log2(np.arange(2,min(k,positives)+2)))
        ndcg.append(float(rel@discount/ideal))
    vals.update(Recall20=float(np.mean(recall)) if recall else float('nan'),
        NDCG20=float(np.mean(ndcg)) if ndcg else float('nan'),
        source_windows_with_positives=len(recall),source_windows_no_positives=no_pos,
        candidates=len(y),positives=pos,weighted_prevalence=float(np.average(y,weights=weight)))
    return vals


def fit_predict(windows, seed):
    rows, selections, fits = [], [], {}
    train = [w for w in windows if w['part']=='train']
    valid = [w for w in windows if w['part']=='validation']
    methods = ['A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson']
    for model in methods:
        state_fit = {}
        for state in (0,1):
            cols = feature_indices(model,state)
            x = np.concatenate([w['X'][w['state']==state][:,cols] for w in train])
            y = np.concatenate([w['y'][w['state']==state] for w in train])
            weight = np.concatenate([w['weight'][w['state']==state] for w in train])
            xv = np.concatenate([w['X'][w['state']==state][:,cols] for w in valid])
            yv = np.concatenate([w['y'][w['state']==state] for w in valid])
            wv = np.concatenate([w['weight'][w['state']==state] for w in valid])
            tick = time.perf_counter()
            if not len(y) or len(np.unique(y)) < 2:
                constant = float(np.average(y,weights=weight)) if len(y) else 0.
                state_fit[state] = ('constant',constant,cols)
                selections.append({'model':model,'state':state,'parameter':'constant','validation_AP':float('nan'),'fit_seconds':time.perf_counter()-tick})
                continue
            scaler = StandardScaler().fit(x, sample_weight=weight)
            x = scaler.transform(x)
            if len(xv): xv = scaler.transform(xv)
            best = None
            settings = (3,7) if model=='A6_tree' else (.1,1.)
            for setting in settings:
                if model=='A6_tree':
                    estimator=HistGradientBoostingClassifier(max_leaf_nodes=setting,max_iter=60,
                        learning_rate=.07,l2_regularization=1,min_samples_leaf=30,
                        early_stopping=False,random_state=seed)
                else:
                    estimator=LogisticRegression(C=setting,max_iter=250,solver='lbfgs',tol=1e-6,random_state=seed)
                estimator.fit(x,y,sample_weight=weight)
                score=estimator.predict_proba(xv)[:,1] if len(xv) else np.zeros(0)
                ap=average_precision_score(yv,score,sample_weight=wv) if yv.sum() else -1.
                if best is None or ap>best[0]: best=(ap,setting,estimator)
            state_fit[state]=(scaler,best[2],cols)
            selections.append({'model':model,'state':state,'parameter':best[1],
                'validation_AP':best[0],'fit_seconds':time.perf_counter()-tick})
        fits[model]=state_fit
    for w in windows:
        if w['part']!='test': continue
        predictions = {}
        for model,state_fit in fits.items():
            tick=time.perf_counter(); pred=np.zeros(len(w['y']))
            for state,(scaler,est,cols) in state_fit.items():
                mask=w['state']==state
                if not mask.any(): continue
                pred[mask]=est if isinstance(scaler,str) else est.predict_proba(scaler.transform(w['X'][mask][:,cols]))[:,1]
            predictions[model]=(pred,True,time.perf_counter()-tick)
        predictions.update({'RA':(w['X'][:,1],False,0.), 'Memory':(w['X'][:,12],False,0.),
            'EdgeBank':((w['X'][:,11]>0).astype(float),False,0.)})
        for model,(pred,is_prob,inference_time) in predictions.items():
            for state,name in ((None,'overall'),(0,'first'),(1,'repeat')):
                mask=np.ones(len(pred),bool) if state is None else w['state']==state
                if not mask.any(): continue
                metrics=metric_values(w['y'][mask],pred[mask],w['pairs'][mask],w['weight'][mask],is_prob)
                rows.append({'T':w['T'],'state':name,'model':model,**metrics,'inference_seconds':inference_time})
    return rows,selections


def paired_bootstrap(rows,cfg,independent_sequences=True):
    """Hierarchical paired circular time-block bootstrap of mean window AP."""
    rng=np.random.default_rng(20261030)
    outputs=[]
    for scenario in sorted({r['scenario'] for r in rows}):
      for state in ('overall','first','repeat'):
        table=defaultdict(dict)
        times=sorted({r['T'] for r in rows if r['scenario']==scenario})
        for r in rows:
            if r['scenario']==scenario and r['state']==state:
                table[r['seed'],r['T']][r['model']]=r['AP']
        comparisons=[(m,'A0') for m in sorted({r['model'] for r in rows}-{'A0'})]
        comparisons += [('A4',reference) for reference in ('A1','A3','A5','A6_tree')]
        for model,reference in comparisons:
            differences={}
            for seed in sorted({key[0] for key in table}):
                d=np.array([table[seed,t].get(model,np.nan)-table[seed,t].get(reference,np.nan) for t in times])
                if np.isfinite(d).any(): differences[seed]=d
            if not differences: continue
            keys=list(differences); draws=[]
            for _ in range(cfg.bootstrap):
                seed_means=[]
                n=len(times)
                shared_starts=rng.integers(0,n,int(np.ceil(n/cfg.block_length)))
                shared_idx=np.concatenate([(s+np.arange(cfg.block_length))%n for s in shared_starts])[:n]
                for seed in rng.choice(keys,len(keys),replace=True):
                    d=differences[seed]
                    if independent_sequences:
                        starts=rng.integers(0,n,int(np.ceil(n/cfg.block_length)))
                        idx=np.concatenate([(s+np.arange(cfg.block_length))%n for s in starts])[:n]
                    else: idx=shared_idx
                    if np.isfinite(d[idx]).any(): seed_means.append(np.nanmean(d[idx]))
                if seed_means: draws.append(np.mean(seed_means))
            outputs.append({'scenario':scenario,'state':state,'model':model,'reference':reference,
                'mean_AP_difference':float(np.mean([np.nanmean(v) for v in differences.values()])),
                'lower95':float(np.quantile(draws,.025)),'upper95':float(np.quantile(draws,.975)),
                'paired_windows':sum(int(np.isfinite(v).sum()) for v in differences.values()),
                'block_length':cfg.block_length,'calendar_windows_per_seed':len(times),
                'bootstrap_scope':'independent synthetic sequences and time blocks' if independent_sequences else 'shared real-network time blocks and sampling seeds'})
    return outputs


def summarize(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['scenario'],r['state'],r['model']].append(r)
    output=[]
    for (scenario,state,model),group in sorted(groups.items()):
        d={'scenario':scenario,'state':state,'model':model,'test_windows':len(group)}
        for metric in ('AP','ROC_AUC','Recall20','NDCG20','Brier'):
            seedmeans=[]
            for seed in sorted({r['seed'] for r in group}):
                vals=[r[metric] for r in group if r['seed']==seed and np.isfinite(r[metric])]
                if vals: seedmeans.append(float(np.mean(vals)))
            d[metric+'_mean']=float(np.mean(seedmeans)) if seedmeans else float('nan')
            d[metric+'_seed_sd']=float(np.std(seedmeans,ddof=1)) if len(seedmeans)>1 else float('nan')
        output.append(d)
    return output


def make_plots(out,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scenarios=sorted({r['scenario'] for r in summary})
    fig,axs=plt.subplots(1,len(scenarios),figsize=(5.7*len(scenarios),4),squeeze=False)
    methods=['A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson']
    for ax,scenario in zip(axs[0],scenarios):
        x=np.arange(len(methods))
        for shift,state,color in ((-.18,'first','#28689a'),(.18,'repeat','#c87932')):
            vals={r['model']:r for r in summary if r['scenario']==scenario and r['state']==state}
            ax.bar(x+shift,[vals[m]['AP_mean'] for m in methods],.36,
                yerr=[vals[m]['AP_seed_sd'] for m in methods],label=state,color=color,capsize=2)
        ax.set_xticks(x,methods,rotation=50,ha='right');ax.set_ylabel('Mean test-window AP')
        ax.set_title(scenario+' synthetic process')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(out/'ablation_ap.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,help='SNAP txt[.gz] or src,dst,time CSV')
    p.add_argument('--time-scale',type=float,default=86400.,help='Divide input timestamps by this; default seconds to days')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55])
    p.add_argument('--scenarios',nargs='+',choices=['null','closure'],default=['null','closure'])
    p.add_argument('--nodes',type=int,default=32);p.add_argument('--duration',type=float,default=90.)
    p.add_argument('--events-per-day',type=float,default=10.)
    p.add_argument('--H',type=float,default=1.);p.add_argument('--W',type=float,default=7.)
    p.add_argument('--tau-r',type=float);p.add_argument('--tau-g',type=float)
    p.add_argument('--delta',type=float);p.add_argument('--kappa',type=float,default=5.)
    p.add_argument('--negatives',type=int,default=0,help='0=full; otherwise negatives per source per risk state')
    p.add_argument('--max-full-pairs',type=int,default=2000000)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--block-length',type=int,default=3)
    args=p.parse_args()
    cfg=Config(nodes=args.nodes,duration=args.duration,events_per_day=args.events_per_day,H=args.H,W=args.W,
        tau_r=args.W/2 if args.tau_r is None else args.tau_r,
        tau_g=args.H if args.tau_g is None else args.tau_g,
        delta=min(3*(args.H if args.tau_g is None else args.tau_g),args.W) if args.delta is None else args.delta,
        kappa=args.kappa,
        negatives=args.negatives,max_full_pairs=args.max_full_pairs,bootstrap=args.bootstrap,block_length=args.block_length)
    numeric=(cfg.H,cfg.W,cfg.tau_r,cfg.tau_g,cfg.delta,cfg.kappa,cfg.duration,cfg.events_per_day,args.time_scale)
    if not np.isfinite(numeric).all() or min(numeric)<=0:
        raise ValueError('Time scales, duration, event rate and kappa must be finite and positive')
    if cfg.nodes<3 or cfg.bootstrap<1 or cfg.block_length<1 or cfg.negatives<0:
        raise ValueError('Invalid nodes/bootstrap/block_length/negatives')
    if any(seed<0 for seed in args.seeds):
        raise ValueError('Random seeds must be nonnegative')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    total=time.perf_counter();rows=[];audits=[];selections=[];data_audit={}
    scenarios=args.scenarios
    if args.input:
        real,report=load_events(args.input,args.time_scale)
        # End immediately after last timestamp; only complete label windows are kept.
        cfg.duration=float(np.nextafter(real[-1,2],np.inf));cfg.nodes=len(np.unique(real[:,:2]))
        scenarios=[args.input.stem];data_audit['input']=report
    with threadpool_limits(limits=1):
      for scenario in scenarios:
        for seed in args.seeds:
            tick=time.perf_counter()
            events=real if args.input else generate_events(cfg,seed,scenario)
            sub=out/f'{scenario}_seed{seed}';sub.mkdir(exist_ok=True)
            np.savetxt(sub/'events.csv',events,delimiter=',',header='src,dst,time',comments='',fmt=['%d','%d','%.12g'])
            windows,audit=build_windows(events,cfg,seed)
            # Candidate and label files are reusable across methods; history-only features are shared.
            np.savez_compressed(sub/'candidates.npz',**{f'w{i}_{k}':w[k] for i,w in enumerate(windows)
                for k in ('pairs','y','state','weight')},T=np.array([w['T'] for w in windows]))
            runrows,selected=fit_predict(windows,seed)
            for collection in (runrows,audit,selected):
                for r in collection: r.update(scenario=scenario,seed=seed)
            rows.extend(runrows);audits.extend(audit);selections.extend(selected)
            write_csv(sub/'window_metrics.csv',runrows);write_csv(sub/'window_audit.csv',audit)
            write_csv(sub/'model_selection.csv',selected)
            data_audit[f'{scenario}_{seed}']={'events':len(events),'runtime_seconds':time.perf_counter()-tick,
                'event_sha256':hashlib.sha256((sub/'events.csv').read_bytes()).hexdigest()}
            print(f'{scenario} seed={seed} events={len(events)} windows={len(windows)} seconds={time.perf_counter()-tick:.2f}',flush=True)
    summary=summarize(rows);bootstrap=paired_bootstrap(rows,cfg,independent_sequences=args.input is None)
    write_csv(out/'window_metrics.csv',rows);write_csv(out/'window_audit.csv',audits)
    write_csv(out/'summary.csv',summary);write_csv(out/'paired_bootstrap.csv',bootstrap)
    write_csv(out/'model_selection.csv',selections)
    make_plots(out,summary)
    try:
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        memory=PMC();memory.cb=ctypes.sizeof(memory)
        get_process=ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype=wintypes.HANDLE
        get_memory=ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]
        get_memory.restype=wintypes.BOOL
        success=get_memory(get_process(),ctypes.byref(memory),memory.cb)
        peak_memory=int(memory.PeakWorkingSetSize) if success and memory.PeakWorkingSetSize else None
    except (AttributeError,OSError): peak_memory=None
    dump_json(out/'manifest.json',{'config':asdict(cfg),'seeds':args.seeds,'scenarios':scenarios,
        'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'sklearn':sklearn.__version__,
        'feature_names':FEATURE_NAMES,'total_seconds':time.perf_counter()-total,'peak_process_working_set_bytes':peak_memory,
        'memory_measurement':'Windows process peak working set, including all runs and imported libraries; null means unavailable',
        'code_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ('run_experiments.py','vctc.py')},
        'candidate_protocol':'full' if cfg.negatives==0 else 'sampled negatives per source and per risk state; all known-node positives',
        'probability_metrics':'inverse inclusion weighted when sampling; sampled ranking metrics are candidate-conditional',
        'aggregation':'unweighted mean over eligible test windows within seed, then mean and SD over seeds',
        'split':'calendar 60/20/20; nonoverlapping complete labels; no refit on validation; state models separate',
        'tuning':'LR C in [0.1,1]; tree leaves in [3,7]; pooled validation AP within risk state',
        'bootstrap_protocol':'seed-equal mean of paired AP differences; full calendar grids retain NaN windows; '+
            ('resample independent synthetic sequences then within-sequence circular blocks' if args.input is None else 'shared circular time blocks across seeds from the same observed network'),
        'limitations':['No real-network claim from synthetic runs','No A8 temporal shuffle or deep baselines in this pilot',
            'Pure Python candidate/core enumeration is not optimized for large dense networks','Bootstrap is a pilot uncertainty estimate from short synthetic sequences'],
        'datasets':data_audit})
    print(f'Completed: {out.resolve()} total_seconds={time.perf_counter()-total:.2f}',flush=True)


if __name__=='__main__': main()
