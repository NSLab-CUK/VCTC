"""Resumable author-model training and fixed-cutoff evaluation.

Default is the original full College/email and sampled-100 MathOverflow panel.
--test-negatives is an explicitly separate sampled comparison, never a substitute.
"""
import argparse,csv,json,os,sys,time,random,hashlib,subprocess
from datetime import datetime,timezone
from pathlib import Path
from author_models import AuthorModel,ROOT,np,torch
sys.path.insert(0,str(ROOT.parent))
import real_suite as rs
from status import update_status
from candidate_cache import fingerprint

def save_checkpoint(path,model,optimizer,progress):
    target=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),progress=progress,
        torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),target)
    os.replace(target,path)

def training_candidates(events,w,seed,dataset):
    cached=ROOT.parent/'real_results'/dataset/'candidates'/str(seed)/f"{w['index']:04d}.npz"
    if cached.exists():
        with np.load(cached) as f:return {k:f[k] for k in ('pairs','y','state','weight')}
    own=ROOT/'candidate_cache'/dataset/str(seed)/f"{w['index']:04d}.npz"
    if not own.exists():
        python=os.environ.get('DEEP_CANONICAL_PYTHON',sys.executable)
        environment=dict(os.environ);environment.pop('DEEP_SYSTEM_ENV',None)
        subprocess.run([python,str(ROOT/'candidate_cache.py'),'--dataset',dataset,'--window',str(w['index']),
            '--seed',str(seed),'--training'],check=True,env=environment)
    with np.load(own) as f:return {k:f[k] for k in ('pairs','y','state','weight')}

def predict(model,sample,batch_size):
    values=np.empty(len(sample['y']),np.float32)
    with torch.no_grad():
        for a in range(0,len(values),batch_size):
            sl=slice(a,a+batch_size);values[sl]=model(sample['pairs'][sl],sample['state'][sl]).sigmoid().cpu().numpy()
    return values

def test_candidates(events,meta,w,seed,negatives):
    if negatives:
        filename=f"test_{w['index']:04d}_neg{negatives}.npz"
        shared=ROOT.parent/'real_results'/meta['name']/'candidates'/str(seed)/filename
        own=ROOT/'candidate_cache'/meta['name']/str(seed)/filename
        if shared.exists():path=shared
        else:
            path=own
            if not path.exists():
                python=os.environ.get('DEEP_CANONICAL_PYTHON',sys.executable)
                environment=dict(os.environ);environment.pop('DEEP_SYSTEM_ENV',None)
                subprocess.run([python,str(ROOT/'candidate_cache.py'),'--dataset',meta['name'],'--window',str(w['index']),
                    '--seed',str(seed),'--negatives',str(negatives)],check=True,env=environment)
        with np.load(path) as f:sample={k:f[k] for k in ('pairs','y','state','weight')}
        return sample,str(path)
    blocks=list(rs.candidate_blocks(events,w['T'],w['H'],'full',seed*100000+w['index'],0,65536))
    return {k:np.concatenate([b[k] for b in blocks]) for k in ('pairs','y','state','weight')},'complete ordered risk set'

def validation(model,events,windows,seed,dataset,H,batch):
    model.eval();ys=[[],[]];ps=[[],[]];ws=[[],[]]
    for w in windows:
        sample=training_candidates(events,w,seed,dataset);model.set_window(w['T'],30*H);model.build_cache()
        p=predict(model,sample,batch)
        for state in (0,1):
            mask=sample['state']==state;ys[state].extend(sample['y'][mask]);ps[state].extend(p[mask]);ws[state].extend(sample['weight'][mask])
    return [float(rs.average_precision_score(ys[s],ps[s],sample_weight=ws[s])) if np.any(ys[s]) else float('nan') for s in (0,1)]

def train(model,events,meta,plan,seed,out,args):
    final=out/'training_complete.json';best=out/'best.pt';latest=out/'latest.pt'
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    progress=dict(epoch=0,next_window=0,best=-1.,stale=0,history=[])
    if final.exists():model.load_state_dict(torch.load(best,map_location=args.device,weights_only=False)['model']);return
    if latest.exists():
        saved=torch.load(latest,map_location=args.device,weights_only=False);model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);progress=saved['progress']
        torch.set_rng_state(saved['torch_rng'].cpu());np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
        if saved['cuda_rng'] and torch.cuda.is_available():torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
    train_windows=[w for w in plan if w['split']=='train'];val=[w for w in plan if w['split']=='validation']
    tick=time.perf_counter()
    for epoch in range(progress['epoch'],args.epochs):
        for wi,w in enumerate(train_windows):
            if wi<progress['next_window']:continue
            start=time.perf_counter();model.train();model.set_window(w['T'],30*meta['H'])
            sample=training_candidates(events,w,seed,meta['name'])
            order=np.random.default_rng(seed*1000000+epoch*10000+w['index']).permutation(len(sample['y']))
            loss_sum=0.;batches=0
            for a in range(0,len(order),args.batch_size):
                ix=order[a:a+args.batch_size];opt.zero_grad()
                logits=model(sample['pairs'][ix],sample['state'][ix]);y=torch.as_tensor(sample['y'][ix],device=args.device).float()
                weights=torch.as_tensor(sample['weight'][ix],device=args.device);states=torch.as_tensor(sample['state'][ix],device=args.device)
                bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none');terms=[]
                for state in (0,1):
                    mask=states==state
                    if mask.any():terms.append((bce[mask]*weights[mask]).sum()/weights[mask].sum())
                loss=torch.stack(terms).mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();loss_sum+=float(loss.detach());batches+=1
            progress.update(epoch=epoch,next_window=wi+1)
            save_checkpoint(latest,model,opt,progress)
            rs.json_save(out/'progress.json',dict(stage='train',epoch=epoch+1,window=w['index'],seed=seed,model=args.model,dataset=meta['name']))
            if wi%10==0:update_status()
            print(json.dumps(dict(stage='train',dataset=meta['name'],model=args.model,seed=seed,epoch=epoch+1,window=w['index'],loss=loss_sum/max(1,batches),seconds=time.perf_counter()-start)),flush=True)
        aps=validation(model,events,val,seed,meta['name'],meta['H'],args.batch_size)
        criterion=float(np.nanmean(aps));progress['history'].append(dict(epoch=epoch+1,AP_first=aps[0],AP_repeat=aps[1],mean_AP=criterion))
        if criterion>progress['best']:
            progress['best']=criterion;progress['stale']=0;save_checkpoint(best,model,opt,progress)
        else:progress['stale']+=1
        progress.update(epoch=epoch+1,next_window=0);save_checkpoint(latest,model,opt,progress)
        rs.json_save(out/'validation.json',progress['history'])
        update_status()
        print(json.dumps(dict(stage='validation',dataset=meta['name'],model=args.model,seed=seed,epoch=epoch+1,AP=aps,stale=progress['stale'])),flush=True)
        if progress['stale']>=args.patience:break
    rs.json_save(final,dict(completed=True,elapsed_seconds_this_invocation=time.perf_counter()-tick,**progress))
    model.load_state_dict(torch.load(best,map_location=args.device,weights_only=False)['model'])

def evaluate(model,events,meta,plan,seed,out,args):
    negatives=args.test_negatives if args.test_negatives is not None else (100 if meta['name']=='mathoverflow' else 0)
    panel=out/f'test_neg{negatives}';panel.mkdir(exist_ok=True);model.eval()
    for w in plan:
        if w['split']!='test':continue
        done=panel/f"window{w['index']:04d}.csv"
        if done.exists() and done.with_suffix('.json').exists():continue
        start=time.perf_counter();model.set_window(w['T'],30*meta['H']);model.build_cache()
        protocol='sampled' if negatives else 'full'
        sample,candidate_source=test_candidates(events,meta,w,seed,negatives)
        inference_start=time.perf_counter();values=predict(model,sample,8192 if model.cache is not None else args.batch_size)
        inference=time.perf_counter()-inference_start;rows=[]
        for risk,name in ((None,'overall'),(0,'first'),(1,'repeat')):
            mask=np.ones(len(values),bool) if risk is None else sample['state']==risk
            if not mask.any():continue
            metrics=rs.fast_metrics(sample['y'][mask],values[mask],sample['pairs'][mask],sample['weight'][mask],True)
            rows.append(dict(scenario=meta['name'],seed=seed,T=w['T'],window=w['index'],state=name,model=args.model,
                protocol=protocol,negatives=negatives,**metrics,inference_seconds=inference))
        rs.pilot.write_csv(done,rows)
        rs.json_save(done.with_suffix('.json'),dict(seconds=time.perf_counter()-start,candidates=len(values),cutoff=w['T'],candidate_source=candidate_source,
            candidate_sha256=fingerprint(sample),model_checkpoint_sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()))
        rs.json_save(out/'progress.json',dict(stage='test',window=w['index'],seed=seed,model=args.model,dataset=meta['name'],negatives=negatives))
        update_status()
        print(json.dumps(dict(stage='test',dataset=meta['name'],model=args.model,seed=seed,window=w['index'],negatives=negatives,candidates=len(values),seconds=time.perf_counter()-start)),flush=True)
    files=sorted(panel.glob('window*.csv'));rows=[r for f in files for r in csv.DictReader(f.open(encoding='utf-8-sig'))]
    rs.pilot.write_csv(panel/'metrics_all.csv',rows)
    rs.json_save(panel/'completed.json',dict(completed=True,windows=len([w for w in plan if w['split']=='test']),protocol='sampled' if negatives else 'full',negatives=negatives))
    update_status()

def already_complete(out,args,plan,dataset):
    if not (out/'training_complete.json').exists():return False
    if args.stage=='train':return True
    negatives=args.test_negatives if args.test_negatives is not None else (100 if dataset=='mathoverflow' else 0)
    panel=out/f'test_neg{negatives}'
    if not (panel/'completed.json').exists():return False
    return all((panel/f"window{w['index']:04d}.csv").exists() and
        (panel/f"window{w['index']:04d}.json").exists() for w in plan if w['split']=='test')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,choices=['TGN','DyGFormer','TPNet','TempME'])
    p.add_argument('--dataset',required=True,choices=list(rs.DATASETS));p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55])
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--patience',type=int,default=3);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--device',default='cpu');p.add_argument('--test-negatives',type=int);p.add_argument('--stage',choices=['train','evaluate','all'],default='all')
    args=p.parse_args()
    if not 1<=args.epochs<=30:raise ValueError('Validation budget must be <=30 checkpoints per seed')
    events,meta=rs.load_dataset(args.dataset);plan=rs.window_plan(events,meta['H'])
    for seed in args.seeds:
        out=ROOT/'results'/args.dataset/args.model/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
        if already_complete(out,args,plan,args.dataset):
            print(json.dumps(dict(stage='skip_completed',dataset=args.dataset,model=args.model,seed=seed)),flush=True)
            continue
        invocation=dict(**vars(args),seed=seed,W=30*meta['H'],H=meta['H'],dim=32,neighbors=8,sequence=32,
            layers=2,learning_rate=.001,selection='mean validation AP over first/repeat; early stopping patience',
            train_candidates='shared per-risk negatives+all positives; inverse inclusion weighted',
            objective='self-normalized per-batch IPW, equally weighted risk heads; ratio-estimator approximation',
            inference_node_cache_batch_size=256,
            gpu_allocator_fraction=float(os.environ.get('DEEP_CUDA_MEMORY_FRACTION','.20')) if args.device.startswith('cuda') else None,
            encoder='author implementation, fixed [T-W,T), symmetric upstream adjacency, ordered two-head readout',
            TGN_gradient='truncated memory replay; gradient through pending last-message update and encoder',
            validation_budget=args.epochs,data_sha256=meta['sha256'],torch=torch.__version__,python=sys.version,
            code_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ('run.py','author_models.py')})
        # Preserve original training provenance across device migration and
        # later sensitivity evaluations; each actual invocation is recorded.
        if not (out/'protocol.json').exists():rs.json_save(out/'protocol.json',invocation)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        resume=out/'latest.pt'
        invocation.update(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            resume_checkpoint_sha256=hashlib.sha256(resume.read_bytes()).hexdigest() if resume.exists() else None)
        rs.json_save(out/'invocations'/f'{stamp}_{os.getpid()}.json',invocation)
        model=AuthorModel(args.model,events,seed=seed,device=args.device)
        if args.stage in ('train','all'):train(model,events,meta,plan,seed,out,args)
        else:model.load_state_dict(torch.load(out/'best.pt',map_location=args.device,weights_only=False)['model'])
        if args.stage in ('evaluate','all'):evaluate(model,events,meta,plan,seed,out,args)
        del model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()

if __name__=='__main__':main()
