"""Print the published training schedule. Use --execute to start it."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BATCH = {'TGN':128, 'TempME':128, 'TPNet':512, 'DyGFormer':512}
DATA = ('college','email','mathoverflow')

def commands(model, dataset, device, primary):
    for name in BATCH if model is None else (model,):
        for graph in DATA if dataset is None else (dataset,):
            args = ['--model', name, '--dataset', graph, '--device', device,
                    '--batch-size', str(BATCH[name]), '--epochs', '10', '--patience', '3',
                    '--seeds','11','22','33','44','55']
            yield args+['--stage','all']
            if graph=='mathoverflow' and not primary:
                for cap in ([20,500] if name in ('TGN','TempME') else [20]):
                    yield args+['--stage','evaluate','--test-negatives',str(cap)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=BATCH)
    parser.add_argument('--dataset',choices=DATA)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--primary-only',action='store_true')
    parser.add_argument('--canonical-python',type=Path,help='Python 3.12 interpreter for shared candidates')
    parser.add_argument('--execute',action='store_true')
    a=parser.parse_args()
    env=os.environ.copy()
    if a.canonical_python:
        canonical = a.canonical_python.absolute()
        if not canonical.is_file():parser.error('Canonical interpreter not found')
        env['DEEP_CANONICAL_PYTHON']=str(canonical)
    if a.device=='cuda':
        if a.execute and not env.get('DEEP_CANONICAL_PYTHON'):
            parser.error('Provide --canonical-python for the CUDA environment')
        env['DEEP_SYSTEM_ENV']='1'
    for cmd in commands(a.model,a.dataset,a.device,a.primary_only):
        print(shlex.join(['python','advanced_baselines/deep_baselines/run.py',*cmd]),flush=True)
        if a.execute:
            subprocess.run([sys.executable,str(HERE/'run.py'),*cmd],check=True,env=env)

if __name__=='__main__':
    main()
