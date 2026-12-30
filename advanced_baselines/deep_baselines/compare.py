"""Replay the archived comparisons or compare locally rerun models with the same A4."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RECORDS = HERE/'records'
sys.path.insert(0, str(HERE.parent))
import combined_comparisons as cc

def read(p):
    opener = gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def check_files():
    locked = json.loads((RECORDS/'sha256.json').read_text('utf8'))
    for path, expected in locked.items():
        if hashlib.sha256((RECORDS/path).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Archived input mismatch: '+path)

def measure(panel, identity, fields):
    return [{k:r[k] for k in fields} for r in cc.summary_rows(panel,identity)]

def verify(rows, reference, fields):
    def indexed(records):
        result = {tuple(str(r[k]) for k in fields):r for r in records}
        if len(result)!=len(records): raise ValueError('Duplicate result key')
        return result
    got, expected = indexed(rows), indexed(reference)
    if got.keys()!=expected.keys():raise ValueError('Different coverage in replay')
    for key, record in expected.items():
        for name,value in record.items():
            if name in fields:continue
            np.testing.assert_allclose(float(got[key][name]),float(value),
                                       atol=1e-15,rtol=1e-12,equal_nan=True,err_msg=str((key,name)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-runs',action='store_true',help='Read local training outputs instead of stored neural metrics')
    parser.add_argument('--primary-only',action='store_true',help='Skip caps 20 and 500')
    parser.add_argument('--model',choices=cc.DEEP_MODELS)
    parser.add_argument('--dataset',choices=['college','email','mathoverflow'])
    args=parser.parse_args()
    check_files()
    workload=json.loads((HERE/'workload.json').read_text('utf8'))
    calendars={a['dataset']:[dict(index=w['window'],T=w['T']) for w in a['test_windows']] for a in workload}
    digest={r['dataset']:r['data_sha256'] for r in read(RECORDS/'runs.csv')}
    def in_scope(r):
        return ((not args.primary_only or r['negatives'] in ('0','100')) and
                (not args.model or r['reference']==args.model) and
                (not args.dataset or r['dataset']==args.dataset))
    pairs=[r for r in read(RECORDS/'paired_vs_A4.csv') if in_scope(r)]
    active={(r['dataset'],int(r['negatives']),r['reference']) for r in pairs}
    keys=active|{(d,n,'A4') for d,n,_ in active}
    expected=[r for r in read(RECORDS/'summary.csv') if (r['dataset'],int(r['negatives']),r['model']) in keys]
    panels={(d,n,m):cc.Panel(d,n,m,'CPU' if m=='A4' else 'Deep',calendars[d],{})
            for d,n,m in sorted(keys)}
    for row in read(RECORDS/'windows.csv.gz'):
        key=(row['scenario'],int(row['negatives']),row['model'])
        if key not in panels or (args.from_runs and key[2]!='A4'): continue
        if row['protocol']!=('sampled' if key[1] else 'full'):raise ValueError('Protocol mismatch')
        panels[key].add(row,int(row['window']))
    for row in read(RECORDS/'fingerprints.csv.gz'):
        d,n,m=row['dataset'],int(row['negatives']),row['model']
        if (d,n,m) not in active:continue
        key=int(row['seed']),int(row['window'])
        panels[d,n,'A4'].hashes[key]=row['A4_hash']
        if not args.from_runs:panels[d,n,m].hashes[key]=row['model_hash']
    out=HERE/('replayed' if not args.from_runs else 'summary')
    out.mkdir(exist_ok=True)
    if args.from_runs:
        cache=cc.HashCache(out/'checkpoint_hashes.json')
        for d,n,m in active:
            panels[d,n,m]=cc.load_deep(HERE.parent,d,n,calendars[d],m,digest[d],cache)
        cache.save()
    rows=[]; comparisons=[]
    for (d,n,m),model in panels.items():
        if not model.is_complete():
            raise RuntimeError(f'Incomplete panel {d}/{n}/{m}: {model.issues}')
        a4=panels[d,n,'A4']
        ok,identity=cc.verify_same_panel(a4,model)
        if not ok:raise RuntimeError(f'Unequal candidate sets {d}/{n}/{m}: {identity}')
        rows.extend(measure(model,identity,expected[0].keys()))
        if m=='A4': continue
        for j,state in enumerate(cc.STATES):
            seed=int.from_bytes(hashlib.sha256(f'{d}|{n}|{state}|20261031'.encode()).digest()[:4],'little')
            result=cc.vectorized_bootstrap(a4.values[:,:,j,0]-model.values[:,:,j,0],1000,3,seed)
            comparisons.append(dict(dataset=d,negatives=n,state=state,model='A4',reference=m,**result))
    if not args.from_runs:
        verify(rows,expected,('dataset','negatives','state','model'))
        verify(comparisons,pairs,('dataset','negatives','state','model','reference'))
    cc.write_csv(out/'summary.csv',rows,[])
    cc.write_csv(out/'paired_vs_A4.csv',comparisons,[])
    print('Local fits' if args.from_runs else 'PASS archived replay',len(active),'panels,',
          len(rows),'summary rows,',len(comparisons),'paired comparisons. See',out.name)

if __name__=='__main__':
    main()
