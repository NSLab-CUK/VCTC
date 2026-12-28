"""Compare reference degeneracy on identical saved auxiliary candidates."""
from pathlib import Path
import argparse
import numpy as np
import csv

HERE=Path(__file__).resolve().parent

def extract(source):
    rows=[]
    for ds in ['collegemsg','email','mathoverflow']:
        H=7 if ds=='mathoverflow' else 1
        for seed in (11,22,33,44,55):
            for d in range(4):
                filename=f'seed{seed}/test_{d}.npz'
                with np.load(source/ds/'baseline'/filename) as base:
                    for variant in ['baseline',f'binned_{H}',f'binned_{3*H}']:
                        with np.load(source/ds/variant/filename) as z:
                            for col in ['pairs','weight','y','Q','state']:
                                assert np.array_equal(base[col],z[col])
                            use=(z['state']==0)&(z['Q']>0)
                            w=z['weight']
                            zero=use&(z['V']<=1e-12)
                            rows.append(dict(dataset=ds,variant=variant,seed=seed,position=d,
                                support_mass=w[use].sum(),zero_mass=w[zero].sum(),
                                positive_support=z['y'][use].sum(),pos_degenerate=z['y'][zero].sum()))
    with (HERE/'results/bin_conditioning.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    extract(parser.parse_args().archive)
