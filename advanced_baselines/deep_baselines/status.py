"""Dependency-free evidence inventory; queued/running is never completed."""
import json,datetime,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=(11,22,33,44,55)
MODELS=('TGN','TempME','TPNet','DyGFormer')

def read_json(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return default

def update_status(print_result=False):
    workloads=json.loads((ROOT/'workload.json').read_text(encoding='utf-8'))
    rows=[];gates=[]
    for workload in workloads:
        dataset=workload['dataset'];expected={w['window'] for w in workload['test_windows']}
        for model in MODELS:
            modelrows=[]
            for seed in SEEDS:
                folder=ROOT/'results'/dataset/model/f'seed{seed}'
                primary=folder/f"test_neg{100 if dataset=='mathoverflow' else 0}"
                complete_windows={int(p.stem.removeprefix('window')) for p in primary.glob('window*.csv') if p.with_suffix('.json').exists()}
                validations=folder/'validation.json';progress=folder/'progress.json'
                entry=dict(dataset=dataset,model=model,seed=seed,trained=(folder/'training_complete.json').exists(),
                    primary_test_complete=(primary/'completed.json').exists() and complete_windows==expected,
                    primary_completed_windows=len(complete_windows),expected_windows=len(expected),
                    validation_checkpoints=len(read_json(validations,[])),progress=read_json(progress))
                rows.append(entry);modelrows.append(entry)
            gates.append(dict(dataset=dataset,model=model,complete=all(r['trained'] and r['primary_test_complete'] for r in modelrows),
                trained_seeds=sum(r['trained'] for r in modelrows),evaluated_seeds=sum(r['primary_test_complete'] for r in modelrows),required_seeds=5,
                completed_windows=sum(r['primary_completed_windows'] for r in modelrows),required_windows=5*len(expected)))
    status=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_complete=sum(r['trained'] for r in rows),
        primary_complete=sum(r['primary_test_complete'] for r in rows),required_model_seed_runs=len(rows),completion_gates=gates,runs=rows)
    target=ROOT/'execution_status.json';tmp=target.with_name(f'.execution_status.{os.getpid()}.tmp');tmp.write_text(json.dumps(status,indent=2),encoding='utf-8');tmp.replace(target)
    if print_result:print(json.dumps(status,indent=2))
    return status

if __name__=='__main__':update_status(True)
