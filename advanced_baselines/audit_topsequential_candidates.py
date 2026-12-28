"""Deterministically replay primary sampled candidates to attach provenance.

This changes no scores or metrics. Each replay must match the recorded counts,
positive counts and weighted prevalence before its canonical hash is recorded.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from mechanism_suite import ROOT,write_json
import real_suite as rs


def main():
    out=ROOT/'topsequential_results'/'mathoverflow'
    events,meta=rs.load_dataset('mathoverflow');H=meta['H'];audit=[]
    for window in rs.window_plan(events,H):
        if window['split']!='test':continue
        path=out/'windows'/f'{window["index"]}.json'
        if not path.exists():continue
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('candidate_protocol_version')!=2:
            raise ValueError('Noncanonical sampled scores cannot be repaired by attaching a different fingerprint')
        signatures=record.get('candidate_sha256',{})
        for seed in [11,22,33,44,55]:
            cache=ROOT/'real_results'/'mathoverflow'/'candidates'/str(seed)/f'test_{window["index"]:04d}_neg100.npz'
            if cache.exists():
                with np.load(cache) as data:c={k:data[k] for k in ('pairs','y','state','weight')}
                source='main canonical candidate NPZ'
            else:
                chunks=list(rs.candidate_blocks(events,window['T'],H,protocol='sampled',seed=seed*100000+window['index'],negatives=100))
                c={k:np.concatenate([chunk[k] for chunk in chunks]) for k in ('pairs','y','state','weight')}
                source='same bundled-NumPy canonical generator and original seed'
            for state,name in [(None,'overall'),(0,'first'),(1,'repeat')]:
                mask=np.ones(len(c['y']),bool) if state is None else c['state']==state
                row=next(m for m in record['metrics'] if m['seed']==seed and m['state']==name)
                if int(mask.sum())!=row['candidates'] or int(c['y'][mask].sum())!=row['positives']:
                    raise ValueError(f'Candidate count replay mismatch at {window["index"]}/{seed}/{name}')
                prevalence=float(np.average(c['y'][mask],weights=c['weight'][mask]))
                if not np.isclose(prevalence,row['weighted_prevalence'],rtol=1e-7,atol=1e-12):
                    raise ValueError('Weighted prevalence replay mismatch')
            digest=rs.candidate_sha256(c['pairs'],c['y'],c['state'],c['weight'])
            if signatures.get(str(seed))!=digest:
                raise ValueError(f'Scored candidate hash disagrees with canonical replay: {window["index"]}/{seed}')
            signatures[str(seed)]=digest
            audit.append(dict(index=window['index'],seed=seed,source=source,sha256=signatures[str(seed)]))
            del c
        record['candidate_sha256']=signatures
        record['fingerprint_method']='deterministic replay after run; same bundled NumPy, canonical generator, data and seed; recorded state counts and weighted prevalence verified'
        temporary=path.with_suffix('.fingerprint.part')
        rs.json_save(temporary,record);temporary.replace(path)
        print(f'FINGERPRINT mathoverflow cutoff={window["index"]}',flush=True)
    write_json(out/'candidate_fingerprint_audit.json',dict(method='deterministic replay after run',numpy=np.__version__,
         records=audit,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':main()
