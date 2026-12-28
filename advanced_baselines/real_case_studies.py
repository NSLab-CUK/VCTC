"""Post-hoc real event examples with independently recomputed mediator terms.

Examples are descriptive, deliberately selected using test outcomes, and are
not a second validation set or evidence of causality. Selection is explicit:
at the earliest eligible test cutoff, choose the largest-Z supported first
positive, largest-Z supported first negative, and smallest-ID unsupported
first positive. All features are nevertheless computed from strict history.
"""
from pathlib import Path
import json
import real_suite as rs
from scalable_features import WindowFeatures
from vctc import kernel_statistics,conditional_moments,kernel_matrix
import numpy as np
from threadpoolctl import threadpool_limits


def explain(events,meta,w,pair,kind,feature,out):
    u,v=map(int,pair);T,H=w['T'],w['H'];W=30*H;tr=W/2;tg=H;delta=min(3*H,W)
    local=events[(events[:,2]>=T-W)&(events[:,2]<T)]
    mediators=sorted(set(local[local[:,0]==u,1].astype(int))&set(local[local[:,1]==v,0].astype(int)))
    mapping={value:key for key,value in meta['node_mapping'].items()}
    terms=[];records=[]
    for mediator in mediators:
        incoming=local[local[:,1]==mediator];outgoing=local[local[:,0]==mediator]
        sin=incoming[incoming[:,0]==u,2];tout=outgoing[outgoing[:,1]==v,2]
        st=kernel_statistics(incoming[:,2],outgoing[:,2],T,tr,tg,delta)
        mu,var=conditional_moments(st,len(sin),len(tout))
        observed=float(kernel_matrix(sin,tout,T,tr,tg,delta).sum())
        terms.append(dict(mediator=int(mediator),original_mediator=mapping[int(mediator)],
            incoming_events=len(incoming),outgoing_events=len(outgoing),source_events=len(sin),target_events=len(tout),
            C=observed,mu=mu,V=var,Q=len(sin)*len(tout),D=observed-mu))
        for direction,rows in (('incoming',incoming),('outgoing',outgoing)):
            for a,b,t in rows:
                records.append(dict(mediator=int(mediator),role=direction,source=int(a),target=int(b),
                    original_source=mapping[int(a)],original_target=mapping[int(b)],relative_day=float(t),
                    original_timestamp_seconds=(float(t)+meta['time_origin_after_scaling'])*86400,
                    candidate_partner=bool(a==u if direction=='incoming' else b==v)))
    aggregate=feature.stats(np.array([[u,v]]))
    for key in ('C','mu','V','Q'):
        np.testing.assert_allclose(sum(t[key] for t in terms),aggregate[key][0],rtol=2e-8,atol=2e-8)
    future=events[(events[:,2]>=T)&(events[:,2]<T+H)&(events[:,0]==u)&(events[:,1]==v)]
    path=out/(meta['name']+'_'+kind);path.mkdir(parents=True,exist_ok=True)
    rs.pilot.write_csv(path/'mediators.csv',terms)
    rs.pilot.write_csv(path/'history_events.csv',records)
    info=dict(dataset=meta['name'],kind=kind,source=u,target=v,original_source=mapping[u],original_target=mapping[v],
        T=T,H=H,W=W,tau_r=tr,tau_g=tg,delta=delta,kappa=5,eps=1e-6,
        label=int(len(future)>0),future_event_days=future[:,2].tolist(),
        statistics={k:float(val[0]) for k,val in aggregate.items()},
        mediator_count=len(terms),dataset_sha256=meta['sha256'],
        selection='Post-hoc descriptive example, at earliest eligible test cutoff; outcomes used for case selection only.',
        verification='Independent event-level mediator sums agree with sparse aggregate C,mu,V,Q.')
    rs.json_save(path/'case.json',info)
    return info


def main():
    out=rs.ROOT/'real_case_studies';out.mkdir(exist_ok=True);cases=[]
    with threadpool_limits(1):
      for name in rs.DATASETS:
        events,meta=rs.load_dataset(name);remaining={'supported_first_positive','supported_first_negative','unsupported_first_positive'}
        for w in rs.window_plan(events,meta['H']):
            if w['split']!='test' or not remaining:continue
            H=w['H'];f=WindowFeatures(events,w['T'],30*H,15*H,H,3*H,H=H,baselines=False)
            ctx=rs.candidate_context(events,w['T'],H);n=ctx['n'];pos=ctx['positive_pairs']
            pkeys=pos[:,0]*n+pos[:,1];new=~rs.contains(ctx['hkeys'],pkeys)
            stat=f.stats(pos)
            candidates={}
            ix=np.flatnonzero(new&(stat['Q']>0))
            if len(ix):candidates['supported_first_positive']=pos[ix[np.argmax(stat['Z'][ix])]]
            ix=np.flatnonzero(new&(stat['Q']==0))
            if len(ix):candidates['unsupported_first_positive']=pos[ix[0]]
            support=f.Q.tocoo();pairs=np.column_stack((support.row,support.col));keys=pairs[:,0].astype(np.int64)*n+pairs[:,1]
            mask=(pairs[:,0]!=pairs[:,1])&~rs.contains(ctx['hkeys'],keys)&~rs.contains(ctx['pkeys'],keys)
            pairs=pairs[mask]
            if len(pairs):candidates['supported_first_negative']=pairs[np.argmax(f.stats(pairs)['Z'])]
            for kind in sorted(remaining&candidates.keys()):
                cases.append(explain(events,meta,w,candidates[kind],kind,f,out));remaining.remove(kind)
            print(name,w['index'],'remaining',sorted(remaining),flush=True)
        if remaining:cases.append(dict(dataset=name,unavailable_case_types=sorted(remaining),reason='No eligible cases in test period'))
    rs.json_save(out/'index.json',cases)

if __name__=='__main__':main()
