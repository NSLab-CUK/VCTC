"""Paired calendar summaries and the conditional Monte Carlo sampling audit."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent/'results'
def distribution(values, other=None, spread=False):
    n=len(values)
    rng=np.random.default_rng(20261208)
    starts=rng.integers(n,size=(3000,(n+2)//3))
    blocks=((starts[:,:,None]+np.arange(3))%n).reshape(3000,-1)[:,:n]
    def measure(v):
        finite=np.isfinite(v)
        count=finite.sum(axis=-1)
        mean=np.nansum(v,axis=-1)/np.maximum(count,1)
        if spread:
            squares=np.nansum((v-np.expand_dims(mean,-1))**2,axis=-1)
            return np.where(count>=2,np.sqrt(squares/np.maximum(count-1,1)),np.nan)
        return np.where(count>0,mean,np.nan)
    if not np.isfinite(values).any():
        return [np.nan]*3+[0]
    vals=measure(values[blocks])
    point=measure(values)
    if other is not None:
        vals-=measure(other[blocks])
        point-=measure(other)
    return [float(point),*np.nanquantile(vals,[.025,.975]),int(np.isfinite(vals).sum())]

def main():
    e=pd.read_csv(ROOT/'email/metrics.csv')
    v=pd.read_csv(ROOT/'email/validation.csv')
    selections=[]
    for state in (0,1):
        grid=v[v.state.eq(state)&v.model.isin(['A4','A4_k1','A4_k20'])]
        best=grid.loc[grid.validation_AP.idxmax()]
        selected=e[(e.state==state)&(e.model==best.model)].copy()
        selected['model']='A4_search6'
        e=pd.concat([e,selected],ignore_index=True)
        selections.append(dict(state=state,model=best.model,C=best.C,validation_AP=best.validation_AP))
    pd.DataFrame(selections).to_csv(ROOT/'tuning_budget.csv',index=False)
    tables=[]
    for (state,stratum),group in e.groupby(['state','stratum']):
        pivot=group.pivot(index='day',columns='model',values='AP')
        pairs=[('A4',m) for m in pivot.columns if m!='A4']
        pairs += [(a,b) for a,b in [('A3','A2'),('A4_last6','A1_last6'),('A4_last6','A0_last6')] if a in pivot and b in pivot]
        for a,b in pairs:
            mask=pivot[a].notna()&pivot[b].notna()
            v,w=pivot[a].where(mask).to_numpy(),pivot[b].where(mask).to_numpy()
            if mask.sum()<2:
                continue
            for stat in ['mean','sd']:
                point,lo,hi,replicates=distribution(v,w,stat=='sd')
                tables.append(dict(state=state,stratum=stratum,A=a,B=b,stat=stat,days=mask.sum(),contrast=point,lo=lo,hi=hi,effective_replicates=replicates))
    pd.DataFrame(tables).to_csv(ROOT/'paired_email.csv',index=False)
    mm=pd.read_csv(ROOT/'email/matching.csv')
    h1=distribution(mm.risk_difference.to_numpy())
    (ROOT/'h1.json').write_text(json.dumps(dict(estimate=h1[0],lo=h1[1],hi=h1[2],eligible=int(mm.eligible.sum()),
        matched_positive=int(mm.positives.sum()),all_positive=int(mm.all_positives.sum()),eligible_days=int(mm.risk_difference.notna().sum()),effective_replicates=h1[3]),indent=2))
    aggregates=[]
    for ds in ['email','mathoverflow']:
        x=pd.read_csv(ROOT/ds/'sampling.csv')
        assert len(x)==45 and len(x[['day','seed','cap']].drop_duplicates())==45
        names=['A0','A1','A4']
        for cap,g in x.groupby('cap'):
            g=g.dropna(subset=['full_'+m for m in names]+['sample_'+m for m in names])
            f=g[['full_'+m for m in names]].to_numpy()
            s=g[['sample_'+m for m in names]].to_numpy()
            full_diff=f[:,2]-f[:,1]
            sample_diff=s[:,2]-s[:,1]
            base_diff=f[:,2]-f[:,0]
            srank=[spearmanr(a,b).statistic for a,b in zip(f,s)]
            aggregates.append(dict(dataset=ds,cap=cap,draws=len(g),full_A4=f[:,2].mean(),sample_A4=s[:,2].mean(),
               bias_A4=(s[:,2]-f[:,2]).mean(),mae_A4=np.abs(s[:,2]-f[:,2]).mean(),
               min_A4_error=(s[:,2]-f[:,2]).min(),max_A4_error=(s[:,2]-f[:,2]).max(),
               exact_order=int(np.all(np.argsort(f,axis=1)==np.argsort(s,axis=1),axis=1).sum()),
               mean_rank_correlation=np.mean(srank),mean_full_delta=full_diff.mean(),mean_sample_delta=sample_diff.mean(),
               mae_delta=np.abs(sample_diff-full_diff).mean(),sign_A1=int((np.sign(full_diff)==np.sign(sample_diff)).sum()),
               sign_A0=int((np.sign(base_diff)==np.sign(s[:,2]-s[:,0])).sum())))
    pd.DataFrame(aggregates).to_csv(ROOT/'sampling_summary.csv',index=False)

if __name__=='__main__':
    main()



