"""Controlled failure-mode experiments, with saved synthetic event streams.

These diagnose limitations, not performance on real observed networks. Every
case uses all legal known-node pairs, five independent process seeds, the
same 7-day warmup, calendar 60/20/20 split, and the existing A0--A7 readouts.
"""
from __future__ import annotations
from dataclasses import asdict,replace
from pathlib import Path
import argparse,csv,hashlib,json,time
import run_experiments as run
import numpy as np
from threadpoolctl import threadpool_limits

DESIGNS={
 'closure_control':'Original raw time-respecting closure generator; W=7 days.',
 'reply_dominated':'With probability .8 reverse one of the latest 100 events; otherwise activity-weighted random target.',
 'exogenous_topics':'Every 7 days choose 8 externally active nodes; 90% of events join two distinct active nodes, independently of past paths.',
 'coarse_timestamps':'Use the closure-control events but round timestamps down to integer days; strict ordering excludes tied events.',
 'short_history':'Use the unchanged closure-control events with W=.25 day, tau_r=.125, delta=.25; all cutoffs retain common 7-day warmup.'}

def generate(cfg,seed,scenario):
    if scenario in ('closure_control','coarse_timestamps','short_history'):
        events=run.generate_events(cfg,seed,'closure')
        if scenario=='coarse_timestamps':events[:,2]=np.floor(events[:,2])
        return events
    rng=np.random.default_rng(seed);events=[]
    activity=rng.lognormal(0,.65,cfg.nodes);activity/=activity.sum()
    for day in range(int(cfg.duration)):
        if day%7==0:topic=rng.choice(cfg.nodes,8,replace=False)
        for t in np.sort(day+rng.random(rng.poisson(cfg.events_per_day))):
            if scenario=='reply_dominated' and events and rng.random()<.8:
                e=events[int(rng.integers(max(0,len(events)-100),len(events)))];u,v=e[1],e[0]
            elif scenario=='exogenous_topics' and rng.random()<.9:
                u,v=rng.choice(topic,2,replace=False)
            else:
                u=int(rng.choice(cfg.nodes,p=activity));p=activity.copy();p[u]=0;p/=p.sum()
                v=int(rng.choice(cfg.nodes,p=p))
            events.append((int(u),int(v),float(t)))
    return np.asarray(events,float)

def read_rows(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    text_fields={'state','model','scenario','part','parameter'}
    for r in rows:
        for k in r.keys()-text_fields:
            try:r[k]=float(r[k])
            except ValueError:pass
        r['seed']=int(r['seed'])
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=run.ROOT/'applicability_results')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    cfg=run.Config();seeds=[11,22,33,44,55];allrows=[];allaudit=[];record={};start=time.perf_counter()
    with threadpool_limits(1):
      for scenario in DESIGNS:
        for seed in seeds:
            sub=out/f'{scenario}_seed{seed}';sub.mkdir(exist_ok=True)
            done=sub/'completed.json'
            if done.exists():
                allrows.extend(read_rows(sub/'window_metrics.csv'));allaudit.extend(read_rows(sub/'window_audit.csv'))
                record[f'{scenario}_{seed}']=json.loads(done.read_text());continue
            tick=time.perf_counter();events=generate(cfg,seed,scenario)
            local=replace(cfg,W=.25,tau_r=.125,delta=.25) if scenario=='short_history' else cfg
            np.savetxt(sub/'events.csv',events,delimiter=',',header='src,dst,time',comments='',fmt=['%d','%d','%.12g'])
            windows,audit=run.build_windows(events,local,seed,warmup=7.)
            for w,a in zip(windows,audit):
                z=w['X'][:,20]
                a.update(nonzero_support_fraction=float(np.mean(w['X'][:,17]>0)),
                         mean_Z=float(np.mean(z)),sd_Z=float(np.std(z)),
                         max_abs_Z=float(np.max(np.abs(z))) if len(z) else 0.)
            rows,selection=run.fit_predict(windows,seed)
            for collection in (rows,audit,selection):
                for r in collection:r.update(scenario=scenario,seed=seed)
            np.savez_compressed(sub/'candidates.npz',**{f'w{i}_{k}':w[k] for i,w in enumerate(windows)
                for k in ('pairs','y','state','weight')},T=np.array([w['T'] for w in windows]))
            run.write_csv(sub/'window_metrics.csv',rows);run.write_csv(sub/'window_audit.csv',audit)
            run.write_csv(sub/'model_selection.csv',selection)
            info={'scenario':scenario,'seed':seed,'config':asdict(local),'seconds':time.perf_counter()-tick,
                  'events':len(events),'windows':len(windows),'event_sha256':hashlib.sha256((sub/'events.csv').read_bytes()).hexdigest()}
            run.dump_json(done,info);record[f'{scenario}_{seed}']=info
            allrows.extend(rows);allaudit.extend(audit)
            print(f'{scenario} seed={seed} seconds={info["seconds"]:.1f}',flush=True)
    run.write_csv(out/'window_metrics.csv',allrows);run.write_csv(out/'window_audit.csv',allaudit)
    run.write_csv(out/'summary.csv',run.summarize(allrows))
    run.write_csv(out/'paired_bootstrap.csv',run.paired_bootstrap(allrows,cfg,independent_sequences=True))
    run.dump_json(out/'manifest.json',{'completed':True,'designs':DESIGNS,'seeds':seeds,
        'common_warmup':7.,'protocol':'full known-node risk sets; all calendar windows; independent synthetic process seeds',
        'records':record,'total_seconds':time.perf_counter()-start,
        'code_sha256':{f:hashlib.sha256((run.ROOT/f).read_bytes()).hexdigest() for f in
                       ('applicability_suite.py','run_experiments.py','vctc.py')}})

if __name__=='__main__':main()
