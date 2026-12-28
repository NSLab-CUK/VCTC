"""Observed data descriptives and exact positive coverage from shared caches."""
from pathlib import Path
from collections import Counter
import argparse,json
import real_suite as rs
import numpy as np


def dataset_audit(name):
    e,meta=rs.load_dataset(name);duration=meta['duration'];n=meta['n_nodes']
    records=[]
    for split,lo,hi in zip(('train','validation','test'),(0,.6*duration,.8*duration),(.6*duration,.8*duration,duration)):
        rows=e[(e[:,2]>=lo)&(e[:,2]<hi)]
        _,tscounts=np.unique(rows[:,2],return_counts=True)
        keys=rows[:,0].astype(np.int64)*n+rows[:,1].astype(np.int64)
        earlier=e[e[:,2]<lo];seen=set((earlier[:,0].astype(np.int64)*n+earlier[:,1].astype(np.int64)).tolist())
        first=0
        # Same-time distinct directed dyads count as first exactly once each.
        for key in keys:
            if int(key) not in seen:first+=1;seen.add(int(key))
        nodes=np.unique(rows[:,:2]).astype(int)
        inact=np.bincount(rows[:,1].astype(int),minlength=n)[nodes]
        outact=np.bincount(rows[:,0].astype(int),minlength=n)[nodes]
        records.append(dict(dataset=name,split=split,start=lo,end=hi,events=len(rows),active_nodes=len(nodes),
            unique_directed_edges=len(np.unique(keys)),first_interaction_events=first,
            repeated_interaction_events=len(rows)-first,
            same_timestamp_event_fraction=float(tscounts[tscounts>1].sum()/len(rows)),
            repeated_identical_records_retained=len(rows)-len(np.unique(rows,axis=0)),
            incoming_q50=float(np.quantile(inact,.5)),incoming_q95=float(np.quantile(inact,.95)),incoming_max=int(inact.max()),
            outgoing_q50=float(np.quantile(outact,.5)),outgoing_q95=float(np.quantile(outact,.95)),outgoing_max=int(outact.max())))
    return records,meta


def coverage(name):
    out=rs.ROOT/'real_results'/name
    if not (out/'plan.json').exists():return []
    rows=[];plan=json.loads((out/'plan.json').read_text())
    e,meta=rs.load_dataset(name)
    for w in plan:
        path=out/'features'/'w30_g1'/'11'/f"{w['index']:04d}.npz"
        if not path.exists():continue
        with np.load(path) as f:X,y,state,weight=f['X'],f['y'],f['state'],f['weight']
        context=rs.candidate_context(e,w['T'],w['H'])
        for risk,label in ((None,'overall'),(0,'first'),(1,'repeat')):
            mask=np.ones(len(y),bool) if risk is None else state==risk
            positive=mask&(y==1);count=int(positive.sum())
            rows.append(dict(dataset=name,split=w['split'],window=w['index'],T=w['T'],state=label,
                known_nodes=len(context['nodes']),all_positive_pairs=count,
                positive_pairs_outside_known_nodes=context['outside'] if risk is None else '',
                positives_with_two_hop=int(np.count_nonzero(X[positive,17]>0)),
                positives_with_nondegenerate_variance=int(np.count_nonzero(X[positive,16]>0)),
                two_hop_positive_coverage=float(np.mean(X[positive,17]>0)) if count else float('nan'),
                nondegenerate_positive_fraction=float(np.mean(X[positive,16]>0)) if count else float('nan'),
                estimated_nondegenerate_candidate_fraction=float(np.average(X[mask,16]>0,weights=weight[mask])) if mask.any() else float('nan'),
                estimated_supported_candidate_fraction=float(np.average(X[mask,17]>0,weights=weight[mask])) if mask.any() else float('nan'),
                all_positives_included=True,negative_summary='IPW estimate from shared seed11 training/validation cache'))
    return rows


def calendar_audit(name):
    e,meta=rs.load_dataset(name);n=meta['n_nodes']
    nodefirst=np.full(n,np.inf)
    np.minimum.at(nodefirst,e[:,0].astype(int),e[:,2]);np.minimum.at(nodefirst,e[:,1].astype(int),e[:,2])
    keys=e[:,0].astype(np.int64)*n+e[:,1].astype(np.int64)
    unique,first=np.unique(keys,return_index=True)
    edgefirst=dict(zip(unique,e[first,2]));windows=[]
    for w in rs.window_plan(e,meta['H']):
        lo,hi=np.searchsorted(e[:,2],[w['T'],w['T']+w['H']],side='left')
        p=np.unique(keys[lo:hi]);known=(nodefirst[p//n]<w['T'])&(nodefirst[p%n]<w['T'])
        p=p[known];repeat=sum(edgefirst[k]<w['T'] for k in p)
        windows.append(dict(dataset=name,split=w['split'],window=w['index'],T=w['T'],H=w['H'],
            future_events=int(hi-lo),known_positive_pairs=len(p),first_positive_pairs=len(p)-repeat,
            repeat_positive_pairs=repeat,known_nodes=int(np.sum(nodefirst<w['T'])),
            zero_positive_window=bool(not len(p))))
    gaps=np.diff(e[:,2]);ids=np.argsort(gaps)[-5:][::-1]
    gaprows=[dict(dataset=name,gap_days=float(gaps[i]),start_day=float(e[i,2]),end_day=float(e[i+1,2])) for i in ids]
    return windows,gaprows


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=rs.ROOT/'data_audit');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);records=[];windows=[];calendar=[];gaps=[];meta={}
    for name in rs.DATASETS:
        rows,m=dataset_audit(name);records.extend(rows);meta[name]={k:v for k,v in m.items() if k!='node_mapping'}
        windows.extend(coverage(name))
        counts,gap=calendar_audit(name);calendar.extend(counts);gaps.extend(gap)
    rs.pilot.write_csv(args.output/'dataset_splits.csv',records)
    rs.pilot.write_csv(args.output/'coverage_windows.csv',windows)
    rs.pilot.write_csv(args.output/'calendar_windows.csv',calendar)
    rs.pilot.write_csv(args.output/'largest_event_gaps.csv',gaps)
    rs.json_save(args.output/'manifest.json',dict(datasets=meta,
        coverage_scope='Currently available default-kernel training/validation caches; all positive labels, IPW candidate summaries.',
        retained_duplicate_policy='Do not deduplicate repeated observed rows without evidence of collection errors.'))

if __name__=='__main__':main()
