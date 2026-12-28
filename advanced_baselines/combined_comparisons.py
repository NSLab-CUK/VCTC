"""Join completed, identical real-network panels and compare every model to A4.

No partial accuracy averages are emitted. Missing/invalid panels are inventoried
in completion.json. Only NumPy and the standard library are imported, keeping
aggregation and chunked bootstrap memory well below 300 MiB.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sys
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
if (ROOT/'_deps').exists():sys.path.insert(0,str(ROOT/'_deps'))
import numpy as np

SEEDS=(11,22,33,44,55)
STATES=('overall','first','repeat')
METRICS=('AP','Recall20','NDCG20','ROC_AUC','Brier','ECE10','candidates','positives','weighted_prevalence')
CPU_MODELS=('A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson','CN','AA','RA','PA',
 'LocalPath','Katz','TemporalCN','TemporalRA','TemporalKatz','EdgeBank','EdgeBankWindow','Frequency',
 'Recency','Memory','Base3Frozen','BPProbability','BPPMI','TKDE_TriadApprox')
DEEP_MODELS=('TGN','TempME','TPNet','DyGFormer')
TOP_MODEL='TopSequential41_q3_u6_RF'
ENGINE_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def number(value):
    try:return float(value)
    except (TypeError,ValueError):return np.nan

def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError,OSError):return default

def atomic_json(path,value):
    temp=path.with_name(path.name+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def write_csv(path,rows,empty_fields):
    temp=path.with_name(path.name+'.part')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else empty_fields)
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)

class HashCache:
    def __init__(self,path):self.path=path;self.cache=read_json(path,{})
    def digest(self,path):
        path=Path(path);stat=path.stat();key=str(path.resolve())
        stamp=[stat.st_size,stat.st_mtime_ns];previous=self.cache.get(key,{})
        if previous.get('stamp')==stamp:return previous['sha256']
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
        after=path.stat()
        if [after.st_size,after.st_mtime_ns]!=stamp:raise RuntimeError(f'File changed during read: {path}')
        value=digest.hexdigest();self.cache[key]={'stamp':stamp,'sha256':value};return value
    def combine(self,paths):
        digest=hashlib.sha256()
        for path in sorted(set(map(str,paths))):
            digest.update(path.encode('utf-8'));digest.update(self.digest(path).encode('ascii'))
        return digest.hexdigest()
    def save(self):atomic_json(self.path,self.cache)

@dataclass
class Panel:
    dataset:str
    negatives:int
    model:str
    source:str
    windows:list
    adaptation:dict
    values:np.ndarray=field(init=False)
    present:np.ndarray=field(init=False)
    hashes:dict=field(default_factory=dict)
    paths:set=field(default_factory=set)
    issues:list=field(default_factory=list)
    def __post_init__(self):
        self.values=np.full((5,len(self.windows),3,len(METRICS)),np.nan)
        self.present=np.zeros((5,len(self.windows),3),bool)
        self.window_index={w['index']:i for i,w in enumerate(self.windows)}
    def issue(self,message):
        if len(self.issues)<12 and message not in self.issues:self.issues.append(message)
    def add(self,row,index):
        try:
            seed=int(row['seed']);state=row['state']
            if seed not in SEEDS or state not in STATES or index not in self.window_index:
                self.issue('unexpected seed, state, or window');return
            s,i,r=SEEDS.index(seed),self.window_index[index],STATES.index(state)
            if self.present[s,i,r]:self.issue('duplicate seed/window/state record');return
            if not math.isclose(number(row.get('T')),self.windows[i]['T'],rel_tol=0,abs_tol=1e-8):
                self.issue('prediction cutoff mismatch');return
            vals=np.array([number(row.get(k)) for k in METRICS])
            candidates,positives=vals[6:8]
            if not np.isfinite(candidates) or candidates<=0 or candidates!=int(candidates) or not 0<=positives<=candidates or positives!=int(positives):
                self.issue('invalid candidate or positive count');return
            if (positives>0)!=np.isfinite(vals[0]):self.issue('AP missingness disagrees with positive labels');return
            if np.isfinite(vals[0]) and not 0<=vals[0]<=1:self.issue('AP outside [0,1]');return
            if not np.isfinite(vals[8]) or not 0<=vals[8]<=1:self.issue('invalid weighted prevalence');return
            self.values[s,i,r]=vals;self.present[s,i,r]=True
        except (ValueError,KeyError,TypeError):self.issue('malformed metric row')
    def is_complete(self):
        if not self.present.all() or self.issues:return False
        counts=self.values[:,:,:,6:8]
        if not np.array_equal(counts[:,:,0],counts[:,:,1]+counts[:,:,2]):
            self.issue('first/repeat counts do not sum to combined risk set');return False
        return True
    def status(self):
        complete=self.is_complete()
        return dict(dataset=self.dataset,negatives=self.negatives,model=self.model,source=self.source,
            complete=complete,observed_records=int(self.present.sum()),required_records=int(self.present.size),
            complete_windows=int(self.present.all(axis=(0,2)).sum()),required_windows=len(self.windows),issues=self.issues.copy())

def cpu_adaptation(model,protocol):
    if model in CPU_MODELS[:9]:
        return {'predictor':'state-specific L2 logistic regression' if model!='A6_tree' else 'state-specific small gradient-boosted trees',
            'training':'all planned training cutoffs; all positives and per-risk uniformly sampled negatives; mean-normalized IPW',
            'selection':'state-specific weighted validation AP; at most 24 temporal/readout configurations',
            'protocol_file':str(protocol)}
    if model=='Base3Frozen':return {'predictor':'author-default Base3 reinitialized on strict history and frozen within prediction window',
        'top_k_policy':'version 2: known nodes, popularity descending, internal ID descending','training':'none'}
    if model in ('BPProbability','BPPMI'):return {'predictor':'explicit candidate-level lag-interval BP/PMI adaptation','exact_original_reproduction':False,'training':'none'}
    if model=='TKDE_TriadApprox':return {'predictor':'user-authorized temporal triad-transition approximation; six H snapshots',
        'exact_original_reproduction':False,'training':'history-only transition/prior estimates, not original paper reproduction'}
    return {'predictor':'declared directed structural, temporal, or memory score','training':'none','structural_window':'30H; tau_r=15H where applicable'}

def load_cpu(root,dataset,neg,windows):
    folder=root/'real_results'/dataset;protocol=folder/'protocol.json'
    panels={m:Panel(dataset,neg,m,'CPU',windows,cpu_adaptation(m,protocol)) for m in CPU_MODELS}
    audit=read_json(root/'base3_topk_audit.json',{})
    dataset_meta=read_json(folder/'metadata.json',{})
    if audit.get('data_sha256',{}).get(dataset)!=dataset_meta.get('sha256'):
        panels['Base3Frozen'].issue('Base3 policy audit raw-data hash mismatch')
    changed={int(x['index']):bool(x['changed']) for x in audit.get('datasets',{}).get(dataset,[])}
    for w in windows:
        path=folder/'test'/f"window{w['index']:04d}_neg{neg}.csv";side=path.with_suffix('.json')
        metadata=read_json(side)
        if not path.exists() or metadata is None:continue
        if not set(SEEDS)<=set(metadata.get('completed_seeds',[])):continue
        if not math.isclose(number(metadata.get('T')),w['T'],abs_tol=1e-8,rel_tol=0):
            for p in panels.values():p.issue('CPU sidecar cutoff mismatch')
            continue
        for p in panels.values():
            p.paths.update([path,side])
            for seed,h in metadata.get('candidate_sha256_by_seed',{}).items():p.hashes[int(seed),w['index']]=h
        with path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                p=panels.get(row.get('model'))
                if p is None:continue
                if int(row.get('negatives',-1))!=neg or row.get('protocol')!=('sampled' if neg else 'full'):
                    p.issue('CPU candidate protocol mismatch');continue
                p.add(row,w['index'])
        if audit.get('policy_version')!=2 or w['index'] not in changed:
            panels['Base3Frozen'].issue('waiting for Base3 version-2 top-K audit')
        elif changed[w['index']] and int(metadata.get('topKpolicy_version',metadata.get('base3_policy_version',0)))<2:
            panels['Base3Frozen'].issue('waiting for targeted Base3 version-2 metric repair')
    for p in panels.values():
        for path in (protocol,folder/'metadata.json'):
            if path.exists():p.paths.add(path)
    if (root/'base3_topk_audit.json').exists():panels['Base3Frozen'].paths.add(root/'base3_topk_audit.json')
    return list(panels.values())

def load_top(root,dataset,neg,windows,datahash):
    name=dataset+f'_neg{neg}' if dataset=='mathoverflow' and neg!=100 else dataset
    folder=root/'topsequential_results'/name;training=root/'topsequential_results'/dataset
    adaptation={'predictor':'41 author topological features per snapshot; q=3 snapshots; state-specific random forests',
        'training':'latest six training cutoffs only (u=6), not the full VCTC training interval; IPW replaces author oversampling',
        'graph':'undirected direction-union snapshot features for directed forecast labels',
        'selection':'all validation cutoffs; RF depth in {6,12}, trees in {50,100}; frozen test fits',
        'upstream_commit':'ef085886e247b001ec4a49ef0f3c829999dc3e0e'}
    panel=Panel(dataset,neg,TOP_MODEL,'TopSequential',windows,adaptation)
    result=read_json(folder/'result.json')
    if result is not None:
        panel.paths.add(folder/'result.json')
        if result.get('dataset',{}).get('sha256')!=datahash:panel.issue('TopSequential raw-data hash mismatch')
        if dataset=='mathoverflow' and result.get('negatives_per_source_state')!=neg:panel.issue('TopSequential sampling protocol mismatch')
    else:panel.issue('waiting for TopSequential dataset result metadata')
    for seed in SEEDS:
        model=training/'cache'/f'models_{seed}.pkl'
        if not model.exists():panel.issue('missing fitted TopSequential seed model')
        else:panel.paths.add(model)
    for w in windows:
        path=folder/'windows'/f"{w['index']}.json";payload=read_json(path)
        if payload is None:continue
        panel.paths.add(path)
        if not math.isclose(number(payload.get('window',{}).get('T')),w['T'],abs_tol=1e-8,rel_tol=0):
            panel.issue('TopSequential sidecar cutoff mismatch');continue
        for seed,h in payload.get('candidate_sha256',{}).items():panel.hashes[int(seed),w['index']]=h
        for row in payload.get('metrics',[]):
            if row.get('model')!=TOP_MODEL:panel.issue('unexpected TopSequential model name');continue
            panel.add(row,w['index'])
    return panel

def load_deep(root,dataset,neg,windows,model,datahash,hashcache):
    panel=Panel(dataset,neg,model,'Deep',windows,{})
    adaptations=[]
    for seed in SEEDS:
        folder=root/'deep_baselines'/'results'/dataset/model/f'seed{seed}';test=folder/f'test_neg{neg}'
        protocol=read_json(folder/'protocol.json');trained=read_json(folder/'training_complete.json');finished=read_json(test/'completed.json')
        if protocol is None or not trained or not trained.get('completed') or not finished or not finished.get('completed'):
            panel.issue('waiting for all five deep training and exact-panel completion markers')
        if protocol:
            panel.paths.add(folder/'protocol.json')
            if protocol.get('data_sha256')!=datahash:panel.issue('deep raw-data hash mismatch')
            adaptations.append({k:protocol[k] for k in ('encoder','TGN_gradient','training_objective','objective','selection','dim','neighbors','sequence','layers','W','H','validation_budget','cache_batch_size') if k in protocol})
        for path in (folder/'training_complete.json',test/'completed.json'):
            if path.exists():panel.paths.add(path)
        best=folder/'best.pt';besthash=hashcache.digest(best) if best.exists() else None
        if besthash:panel.paths.add(best)
        else:panel.issue('missing deep checkpoint')
        for w in windows:
            path=test/f"window{w['index']:04d}.csv";side=path.with_suffix('.json');payload=read_json(side)
            if not path.exists() or payload is None:continue
            panel.paths.update([path,side])
            if not math.isclose(number(payload.get('cutoff')),w['T'],abs_tol=1e-8,rel_tol=0):panel.issue('deep cutoff mismatch');continue
            if payload.get('model_checkpoint_sha256')!=besthash:panel.issue('deep test predictions do not match final selected checkpoint')
            if payload.get('candidate_sha256'):panel.hashes[seed,w['index']]=payload['candidate_sha256']
            with path.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    if row.get('model')!=model or int(row.get('seed',-1))!=seed:panel.issue('deep model or seed mismatch');continue
                    if int(row.get('negatives',-1))!=neg or row.get('protocol')!=('sampled' if neg else 'full'):
                        panel.issue('deep candidate protocol mismatch');continue
                    panel.add(row,w['index'])
    panel.adaptation={'encoder_source':'genuine pinned author code with fixed-window adapters',
        'training':'shared sampled candidates; self-normalized per-mini-batch IPW; equal weighting of the two risk-state losses',
        'history':'strict [T-30H,T), frozen through future horizon',
        'checkpoint_selection':'mean first/repeat validation AP; shared encoder and two directed heads',
        'protocol_variants':list({json.dumps(a,sort_keys=True) for a in adaptations})}
    return panel

def verify_same_panel(reference,other):
    if not reference.is_complete() or not other.is_complete():return False,'waiting for complete method panel'
    if not np.array_equal(reference.values[:,:,:,6:8],other.values[:,:,:,6:8]):return False,'candidate or label counts differ'
    if not np.allclose(reference.values[:,:,:,8],other.values[:,:,:,8],rtol=2e-6,atol=1e-12):return False,'weighted class prevalence differs'
    if not np.array_equal(np.isfinite(reference.values[:,:,:,0]),np.isfinite(other.values[:,:,:,0])):return False,'AP calendar missingness differs'
    comparisons=0
    for seed in SEEDS:
        for w in reference.windows:
            key=seed,w['index'];a=reference.hashes.get(key);b=other.hashes.get(key)
            if a and b:
                if a!=b:return False,'canonical candidate fingerprints differ'
                comparisons+=1
            elif reference.negatives and reference.source!=other.source:
                return False,'waiting for sampled-candidate canonical fingerprint'
    if comparisons==5*len(reference.windows):return True,'canonical candidate hashes and all risk-state counts match'
    if reference.source==other.source:return True,'same CPU candidate generation; exact seed/window/risk-state count and prevalence match'
    return True,'full known-node risk set; common data and cutoff; all seed/window/risk-state counts and prevalence match'

def vectorized_bootstrap(differences,repetitions=1000,block_length=3,rng_seed=20261031):
    """Shared calendar blocks across real-network seeds; seed-equal estimator."""
    differences=np.asarray(differences,float)
    if differences.ndim!=2:raise ValueError('differences must be seed by calendar window')
    valid=np.isfinite(differences);counts=valid.sum(axis=1)
    seed_means=np.divide(np.nansum(differences,axis=1),counts,out=np.full(len(counts),np.nan),where=counts>0)
    estimate=float(np.nanmean(seed_means)) if np.isfinite(seed_means).any() else np.nan
    rng=np.random.default_rng(rng_seed);nseeds,n= differences.shape;draws=[]
    for offset in range(0,repetitions,128):
        b=min(128,repetitions-offset)
        starts=rng.integers(0,n,(b,int(np.ceil(n/block_length))))
        timeidx=((starts[:,:,None]+np.arange(block_length))%n).reshape(b,-1)[:,:n]
        seedidx=rng.integers(0,nseeds,(b,nseeds))
        sampled=differences[seedidx[:,:,None],timeidx[:,None,:]]
        count=np.isfinite(sampled).sum(axis=2)
        means=np.divide(np.nansum(sampled,axis=2),count,out=np.full((b,nseeds),np.nan),where=count>0)
        defined=np.isfinite(means).sum(axis=1)
        replicate=np.divide(np.nansum(means,axis=1),defined,out=np.full(b,np.nan),where=defined>0)
        draws.extend(replicate[np.isfinite(replicate)].tolist())
    return dict(mean_AP_difference=estimate,lower95=float(np.quantile(draws,.025)) if draws else np.nan,
        upper95=float(np.quantile(draws,.975)) if draws else np.nan,paired_valid_windows=int(valid.sum()),
        calendar_windows_per_seed=n,seeds=nseeds,bootstrap_attempts=repetitions,effective_replicates=len(draws),
        block_length=block_length,rng_seed=rng_seed)

def summary_rows(panel,identity):
    rows=[]
    metadata=dict(dataset=panel.dataset,negatives=panel.negatives,primary_panel=panel.negatives in (0,100),
        candidate_protocol='full known-node risk set' if not panel.negatives else f'{panel.negatives} negatives/source/state plus all positives',
        model=panel.model,source=panel.source,training_adaptation=json.dumps(panel.adaptation,sort_keys=True,ensure_ascii=False),
        candidate_identity_validation=identity,seeds=5,calendar_windows_per_seed=len(panel.windows))
    for r,state in enumerate(STATES):
        row={**metadata,'state':state}
        for j,metric in enumerate(METRICS[:6]):
            x=panel.values[:,:,r,j];count=np.isfinite(x).sum(axis=1)
            means=np.divide(np.nansum(x,axis=1),count,out=np.full(5,np.nan),where=count>0)
            means=means[np.isfinite(means)]
            row[metric+'_mean']=float(means.mean()) if len(means) else np.nan
            row[metric+'_seed_sd']=float(means.std(ddof=1)) if len(means)>1 else np.nan
            row[metric+'_eligible_seed_windows']=int(count.sum())
        row['total_scored_candidates']=int(panel.values[:,:,r,6].sum())
        row['total_positive_labels']=int(panel.values[:,:,r,7].sum())
        rows.append(row)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    if args.bootstrap<1:parser.error('--bootstrap must be positive')
    root=args.root.resolve();out=args.output or root/'combined_results';out.mkdir(parents=True,exist_ok=True)
    hashcache=HashCache(out/'file_hash_cache.json');cached=read_json(out/'comparison_cache.json',{})
    summaries=[];comparisons=[];statuses=[];recomputed=0;reused=0
    for dataset in ('college','email','mathoverflow'):
        plan=read_json(root/'real_results'/dataset/'plan.json');meta=read_json(root/'real_results'/dataset/'metadata.json')
        if plan is None or meta is None:
            statuses.append({'dataset':dataset,'complete':False,'issues':['missing shared plan or metadata']});continue
        windows=[w for w in plan if w['split']=='test']
        if not windows:continue
        for neg in ([100,20,500] if dataset=='mathoverflow' else [0]):
            panels=load_cpu(root,dataset,neg,windows);reference=next(p for p in panels if p.model=='A4')
            panels.append(load_top(root,dataset,neg,windows,meta['sha256']))
            panels.extend(load_deep(root,dataset,neg,windows,m,meta['sha256'],hashcache) for m in DEEP_MODELS)
            for panel in panels:
                status=panel.status()
                valid,identity=verify_same_panel(reference,panel)
                status.update(reference_complete=reference.is_complete(),comparable_to_A4=valid,candidate_identity_validation=identity)
                statuses.append(status)
                if not valid:continue
                summaries.extend(summary_rows(panel,identity))
                if panel.model=='A4':continue
                signature=hashcache.combine(panel.paths|reference.paths)
                for r,state in enumerate(STATES):
                    key=f'{dataset}|{neg}|{panel.source}|{panel.model}|{state}'
                    digest=hashlib.sha256((signature+f'|{ENGINE_SHA256}|{args.bootstrap}|3|'+state).encode()).hexdigest()
                    if cached.get(key,{}).get('input_digest')==digest:
                        result=cached[key]['result'];reused+=1
                    else:
                        rng_seed=int.from_bytes(hashlib.sha256(f'{dataset}|{neg}|{state}|20261031'.encode()).digest()[:4],'little')
                        result=vectorized_bootstrap(reference.values[:,:,r,0]-panel.values[:,:,r,0],args.bootstrap,3,rng_seed)
                        cached[key]={'input_digest':digest,'result':{k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in result.items()}}
                        result=cached[key]['result']
                        recomputed+=1
                    comparisons.append(dict(dataset=dataset,negatives=neg,primary_panel=neg in (0,100),state=state,
                        model='A4',reference=panel.model,reference_source=panel.source,
                        contrast='A4 minus comparator; positive favors A4',candidate_identity_validation=identity,
                        training_adaptation=json.dumps(panel.adaptation,sort_keys=True,ensure_ascii=False),**result))
    write_csv(out/'summary.csv',summaries,['dataset','negatives','model','state','AP_mean'])
    write_csv(out/'paired_vs_A4.csv',comparisons,['dataset','negatives','state','model','reference','mean_AP_difference','lower95','upper95'])
    atomic_json(out/'comparison_cache.json',cached);hashcache.save()
    atomic_json(out/'completion.json',dict(updated_utc=datetime.now(timezone.utc).isoformat(),
        completed=bool(statuses) and len(statuses)==32*5 and all(s.get('comparable_to_A4',False) for s in statuses),
        complete=bool(statuses) and len(statuses)==32*5 and all(s.get('comparable_to_A4',False) for s in statuses),
        complete_method_panels=sum(s.get('comparable_to_A4',False) for s in statuses),expected_method_panels=32*5,
        summary_rows=len(summaries),paired_rows=len(comparisons),bootstrap_recomputed=recomputed,bootstrap_reused=reused,
        protocol={'seeds':list(SEEDS),'aggregation':'mean defined calendar-window metric within seed, then equal seed means',
            'bootstrap':'shared real-network circular calendar blocks across resampled seeds; empty resamples omitted and counted',
            'attempts':args.bootstrap,'block_length':3,'multiplicity':'exploratory, no multiplicity correction',
            'sampled_gate':'external sampled methods require matching canonical candidate fingerprints for every seed/window',
            'partial_results':'never emitted as main averages or intervals'},panels=statuses))
    print(f'Complete comparable panels: {sum(s.get("comparable_to_A4",False) for s in statuses)}/{32*5}; comparisons={len(comparisons)}; bootstrap cached={reused}, new={recomputed}')

if __name__=='__main__':main()
