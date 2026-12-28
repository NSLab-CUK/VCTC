"""Durable hidden scheduler for the actual complete CPU workload.

Adopt already running stages with --adopt dataset:stage:pid. At most one full
evaluation runs at once; a second preparation/fitting stage may use spare CPU.
The scheduler never marks an unexecuted test panel complete.
"""
from __future__ import annotations
import argparse,ctypes,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STAGES=['prepare','fit','evaluate','base3_repair','summarize']
DATASETS=['college','email','mathoverflow']

def now():return datetime.now(timezone.utc).isoformat()

def process_signature(pid):
    """Windows creation timestamp also prevents PID-reuse confusion."""
    from ctypes import wintypes
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    handle=kernel.OpenProcess(0x1000|0x100000,False,int(pid))
    if not handle:return None
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    try:
        exit_code=wintypes.DWORD()
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(exit_code)) or exit_code.value!=259:return None
        created=wintypes.FILETIME();exited=wintypes.FILETIME();kt=wintypes.FILETIME();ut=wintypes.FILETIME()
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
        if not kernel.GetProcessTimes(handle,ctypes.byref(created),ctypes.byref(exited),ctypes.byref(kt),ctypes.byref(ut)):return None
        return (created.dwHighDateTime<<32)|created.dwLowDateTime
    finally:kernel.CloseHandle(handle)

def atomic_json(path,obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)

def stage_complete(base,dataset,stage):
    marker=base/dataset/f'completed_{stage}.json'
    if not marker.exists():return False
    try:
        if not json.loads(marker.read_text(encoding='utf-8')).get('completed'):return False
    except (ValueError,OSError):return False
    if stage=='fit':
        return all((base/dataset/'models'/f'seed{seed}_state{state}.pkl').exists() for seed in [11,22,33,44,55] for state in [0,1])
    if stage=='summarize':
        if not stage_complete(base,dataset,'evaluate'):return False
        if not stage_complete(base,dataset,'base3_repair'):return False
        summary=base/dataset/'summary.csv'
        if not summary.exists():return False
        latest=max((p.stat().st_mtime for p in (base/dataset/'test').glob('*.csv')),default=0)
        return summary.stat().st_mtime>=latest
    if stage=='evaluate':
        try:plan=json.loads((base/dataset/'plan.json').read_text(encoding='utf-8'))
        except (ValueError,OSError):return False
        for w in plan:
            if w['split']!='test':continue
            for neg in ([100,20,500] if dataset=='mathoverflow' else [0]):
                stem=base/dataset/'test'/f"window{w['index']:04d}_neg{neg}"
                if not stem.with_suffix('.csv').exists() or not stem.with_suffix('.json').exists():return False
                try:meta=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
                except (ValueError,OSError):return False
                if not {11,22,33,44,55}<=set(meta.get('completed_seeds',[])):return False
        return True
    return True

def progress(base):
    result={}
    for dataset in DATASETS:
        planfile=base/dataset/'plan.json'
        try:plan=json.loads(planfile.read_text(encoding='utf-8'))
        except (ValueError,OSError):plan=[]
        tests=[w for w in plan if w['split']=='test']
        expected=len(tests)*(3 if dataset=='mathoverflow' else 1)
        completed=sum(1 for p in (base/dataset/'test').glob('*.json'))
        result[dataset]={'completed_stages':[s for s in STAGES if stage_complete(base,dataset,s)],
            'complete_test_panels':completed,'expected_test_panels':expected,
            'test_protocols':[100,20,500] if dataset=='mathoverflow' else ['full']}
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'real_results')
    parser.add_argument('--adopt',nargs='*',default=[])
    parser.add_argument('--max-running',type=int,default=2)
    parser.add_argument('--finalizer',type=Path)
    args=parser.parse_args();base=args.output.resolve();base.mkdir(exist_ok=True)
    lock=base/'queue_lock.json'
    if lock.exists():
        previous=json.loads(lock.read_text(encoding='utf-8'))
        if process_signature(previous['pid'])==previous.get('signature'):
            raise SystemExit('An existing queue is still running; refusing a duplicate scheduler.')
    signature=process_signature(os.getpid())
    atomic_json(lock,{'pid':os.getpid(),'signature':signature,'started':now()})
    statusfile=base/'queue_status.json';running={};attempts={};children={};failed=[]
    # Recover live workers from a previous scheduler, then apply explicit adoptions.
    if statusfile.exists():
        previous=json.loads(statusfile.read_text(encoding='utf-8'))
        for task in previous.get('running',[]):
            if process_signature(task['pid'])==task.get('signature'):
                running[task['dataset'],task['stage']]=task
    for spec in args.adopt:
        dataset,stage,pid=spec.split(':');pid=int(pid)
        if dataset not in DATASETS or stage not in STAGES:raise ValueError(spec)
        sig=process_signature(pid)
        if sig is not None:running[dataset,stage]={'dataset':dataset,'stage':stage,'pid':pid,'signature':sig,'adopted':True,'started':now()}
    logdir=base/'queue_logs';logdir.mkdir(exist_ok=True)
    while True:
        for key,task in list(running.items()):
            child=children.get(key)
            alive=child.poll() is None if child is not None else process_signature(task['pid'])==task['signature']
            if alive:continue
            del running[key]
            if not stage_complete(base,*key):
                attempts[key]=attempts.get(key,0)+1
                if attempts[key]>=2:failed.append({'dataset':key[0],'stage':key[1],'log':task.get('log'),'time':now()})
        if failed:
            atomic_json(statusfile,{'status':'failed','updated':now(),'pid':os.getpid(),'running':list(running.values()),'failures':failed,'progress':progress(base)})
            return 1
        for dataset in DATASETS:
            if len(running)>=args.max_running:break
            for index,stage in enumerate(STAGES):
                key=dataset,stage
                if stage_complete(base,dataset,stage):continue
                if key in running:break
                if index and not stage_complete(base,dataset,STAGES[index-1]):break
                if any(task['dataset']==dataset for task in running.values()):break
                if stage=='evaluate' and any(task['stage']=='evaluate' for task in running.values()):break
                log=logdir/f'{dataset}_{stage}.log'
                command=[sys.executable,str(ROOT/'real_suite.py'),'--dataset',dataset,'--stage',stage,
                         '--output',str(base),'--threads','4' if stage=='evaluate' else '2']
                env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
                with log.open('ab') as stream:
                    stream.write(f'\n[{now()}] START {command}\n'.encode())
                    child=subprocess.Popen(command,cwd=ROOT.parent,stdout=stream,stderr=subprocess.STDOUT,env=env,
                        creationflags=subprocess.CREATE_NO_WINDOW)
                task={'dataset':dataset,'stage':stage,'pid':child.pid,'signature':process_signature(child.pid),
                    'adopted':False,'started':now(),'log':str(log)}
                children[key]=child;running[key]=task
                print(f"Started {dataset}/{stage} pid={child.pid}",flush=True)
                break
        finished=all(stage_complete(base,d,s) for d in DATASETS for s in STAGES)
        atomic_json(statusfile,{'status':'complete' if finished else 'running','updated':now(),'pid':os.getpid(),
            'running':list(running.values()),'progress':progress(base)})
        if finished:
            finalizer=args.finalizer
            config=base/'queue_finalize.json'
            if finalizer is None and config.exists():finalizer=Path(json.loads(config.read_text(encoding='utf-8'))['script'])
            if finalizer:
                result=subprocess.run([sys.executable,str(finalizer)],cwd=ROOT.parent,creationflags=subprocess.CREATE_NO_WINDOW)
                if result.returncode:return result.returncode
            return 0
        time.sleep(10)

if __name__=='__main__':raise SystemExit(main())
