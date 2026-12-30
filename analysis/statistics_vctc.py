"""Regenerate the numerical tables from saved, non-executable inputs."""
from pathlib import Path
import csv,hashlib,json,itertools
import numpy as np
base=Path(__file__).resolve().parent
src=base/'inputs';out=base/'outputs';out.mkdir(exist_ok=True)
def read(name):
    with (src/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def verify():
    manifest=base/'checksums.json'
    checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.iterdir()) if p.is_file()}
    if checks!=json.loads(manifest.read_text()):raise ValueError('Input list or SHA-256 mismatch. Restore the original inputs.')
def variance():
    results=[]
    for graph,n in [('college',27765),('email',752547),('mathoverflow',21385)]:
        with np.load(src/f'moments_{graph}.npz',allow_pickle=False) as z:
            mu,V,B,I=[z[k].astype(float) for k in ['mu','V','B','I']]
        assert len(mu)==n and min(mu)>0 and min(B)>0 and min(I)>=0 and min(V)>=0
        assert np.all(I<=B+1e-12) and np.all(B<=mu*(1+1.e-6))
        R=V/mu;W=B/mu;diag=I/mu;cov=(V-I)/mu
        assert np.allclose(R,W-(B-I)/mu+cov,rtol=1.e-12,atol=1.e-12)
        results.append(dict(graph=graph,N=n,median_V_mu=np.median(R),pct_below_half=100*np.mean(R<.5),
          count_above_two=np.sum(R>2),mean_B_mu=np.mean(W),mean_B_minus_I_mu=np.mean(W-diag),
          mean_I_mu=np.mean(diag),mean_cov_mu=np.mean(cov),mean_V_mu=np.mean(R),
          median_V_B=np.median(V/B),pct_V_gt_B=100*np.mean(V>B)))
    write('weighted_variance.csv',results)
def ap(y,x,w):
    """Threshold-grouped AP (all positives have weight 1)."""
    assert y.sum()>0 and np.all(w[y==1]==1)
    vals,ii=np.unique(x,return_inverse=True)
    p=np.bincount(ii,weights=y,minlength=len(vals))[::-1]
    t=np.bincount(ii,weights=w.astype(float),minlength=len(vals))[::-1]
    return (p*np.cumsum(p)/np.cumsum(t)).sum()/p.sum()
def selection():
    seeds=[11,22,33,44,55];models=('A1','A4');objectives=['pooled','daily']
    fits={(r['model'],int(r['seed'])):r for r in read('college_models.csv')}
    rankings={};table={};summaries=[];test=read('college_test.csv')
    tests={};top=[]
    for m,s in fits:
        rows=sorted([z for z in test if (z['model'],int(z['seed']))==(m,s)],key=lambda z:int(z['window']))
        assert len(rows)==38 and all(int(z['positives'])>0 for z in rows)
        tests[m,s]=np.mean([float(r['AP']) for r in rows])
    def pars(m,s):
        a=fits[m,s];return '/'.join([a['grid'],a['C']]+([a['kappa']] if m=='A4' else []))
    for d in seeds:
        with np.load(src/f'validation_{d}.npz',allow_pickle=False) as z:
            y=z['y'];w=z['weight'];idx=z['idx']
            assert len(y)==15995 and y.sum()==795
            informative=np.unique(idx[y==1]);assert len(informative)==len(np.unique(idx))==38
            for (m,s),f in fits.items():
                pred=z[f'{m}_{s}']
                if not np.isfinite(pred).all():raise ValueError('Missing prediction')
                order=np.argsort(-pred,kind='stable')
                rankings[f'{m}_{s}_draw_{d}']=order.astype('<i4')
                pooled=ap(y,pred,w)
                if s==d:
                    assert abs(float(f['pooled'])-pooled)<1e-12
                    for i in informative:
                        t=idx==i
                        top.append(dict(model=m,fit=s,window=i,positives=int(y[t].sum()),
                            negatives=int((1-y[t]).sum()),positive_only_max=int(pred[t&(y==1)].max()>pred[t&(y==0)].max())))
                daily=np.mean([ap(y[idx==i],pred[idx==i],w[idx==i]) for i in informative])
                table[m,s,d,'pooled']=pooled
                table[m,s,d,'daily']=daily
                summaries.append(dict(family=m,fit=s,validation_draw=d,parameters=pars(m,s),pooled=pooled,daily=daily,archived_test_AP=tests[m,s]))
    assert len(rankings)==len(summaries)==50
    np.savez_compressed(out/'rankings.npz',**rankings)
    write('validation_scores.csv',summaries)
    write('validation_top_groups.csv',top)
    for m in models:
        assert sum(r['positive_only_max'] for r in top if r['model']==m)==189
    ref=np.mean([tests['A4',s]-tests['A1',s] for s in seeds])
    assert abs(ref-0.0008871368558551)<1e-12
    detail=[];comp=[];agg=[]
    for d1,d2 in itertools.combinations(seeds,2):
        # Neither validation draw participated in selecting these three fits.
        pool=[s for s in seeds if s not in (d1,d2)]
        selected={}
        for d,obj in itertools.product([d1,d2],objectives):
            pick={}
            for m in models:
                v=[table[m,s,d,obj] for s in pool]
                pick[m]=pool[int(np.argmax(v))]
            gap=tests['A4',pick['A4']]-tests['A1',pick['A1']]
            rec=dict(hold1=d1,hold2=d2,draw=d,objective=obj,**pick,par1=pars('A1',pick['A1']),par4=pars('A4',pick['A4']),
                val1=table['A1',pick['A1'],d,obj],val4=table['A4',pick['A4'],d,obj],
                test1=tests['A1',pick['A1']],test4=tests['A4',pick['A4']],gap=gap)
            detail.append(rec);selected[d,obj]=rec
        def compare(what,r,t):
            comp.append(dict(hold1=d1,hold2=d2,contrast=what,draw1=r['draw'],draw2=t['draw'],
                fit1=int(r['A1']!=t['A1']),fit4=int(r['A4']!=t['A4']),
                par1=int(r['par1']!=t['par1']),par4=int(r['par4']!=t['par4']),
                sign_flip=int(r['gap']*t['gap']<0),gap1=r['gap'],gap2=t['gap']))
        for d in [d1,d2]:compare('objective',selected[d,'pooled'],selected[d,'daily'])
        for obj in objectives:compare(obj+'_draw',selected[d1,obj],selected[d2,obj])
    assert len(detail)==40
    write('choices.csv',detail);write('switches.csv',comp)
    for k in ['objective','pooled_draw','daily_draw']:
        rows=[r for r in comp if r['contrast']==k]
        assert len(rows)==(20 if k=='objective' else 10)
        agg.append(dict(contrast=k,N=len(rows),**{a:sum(r[a] for r in rows) for a in ['fit1','fit4','par1','par4','sign_flip']}))
    write('switch_counts.csv',agg)
    contrasts=[]
    for obj in objectives:
        rows=[r for r in detail if r['objective']==obj]
        v=np.array([r['gap'] for r in rows])
        contrasts.append(dict(objective=obj,N=len(v),positive=sum(v>0),zero=sum(v==0),negative=sum(v<0),
          minimum=np.min(v),median=np.median(v),maximum=np.max(v),mean=np.mean(v),original=ref))
    write('validation_contrasts.csv',contrasts)
