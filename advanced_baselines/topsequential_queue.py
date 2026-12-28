"""Durable continuation for required negative-sampling sensitivity panels.

Wait for the already-running primary job, then execute MathOverflow 20 and 500
negative targets with its frozen models. All children use hidden windows.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mechanism_suite import ROOT,write_json
import real_suite as rs


def primary_ready(out):
    for dataset in rs.DATASETS:
        events,meta=rs.load_dataset(dataset)
        tests=[w for w in rs.window_plan(events,meta['H']) if w['split']=='test']
        for w in tests:
            path=out/dataset/'windows'/f'{w["index"]}.json'
            if not path.exists():return False
            try:r=json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:return False
            if {(m['seed'],m['state']) for m in r['metrics']}!={(s,k) for s in [11,22,33,44,55] for k in ['overall','first','repeat']}:return False
            if dataset=='mathoverflow':
                if r.get('candidate_protocol_version')!=2:return False
                if set(r.get('candidate_sha256',{}))!={'11','22','33','44','55'}:return False
        if dataset=='mathoverflow':
            result=out/dataset/'result.json'
            if not result.exists():return False
            if json.loads(result.read_text(encoding='utf-8')).get('candidate_protocol_version')!=2:return False
    return True


def main():
    out=ROOT/'topsequential_results';out.mkdir(exist_ok=True)
    state=out/'queue_state.json';log=out/'extension_queue.log'
    write_json(state,dict(pid=os.getpid(),status='waiting_for_primary',remaining=[20,500]))
    while not primary_ready(out):time.sleep(30)
    write_json(state,dict(pid=os.getpid(),status='auditing_primary_candidate_fingerprints',remaining=[20,500]))
    with log.open('a',encoding='utf-8') as stream:
        replay=subprocess.run([sys.executable,str(ROOT/'audit_topsequential_candidates.py')],
             stdout=stream,stderr=subprocess.STDOUT,creationflags=0x08000000 if sys.platform=='win32' else 0)
    if replay.returncode:
        write_json(state,dict(pid=os.getpid(),status='failed_primary_fingerprints',returncode=replay.returncode));return
    summary=subprocess.run([sys.executable,str(ROOT/'summarize_topsequential.py')],
        capture_output=True,text=True,creationflags=0x08000000 if sys.platform=='win32' else 0)
    if summary.returncode:
        write_json(state,dict(pid=os.getpid(),status='failed_primary_summary',returncode=summary.returncode,
                             stderr=summary.stderr));return
    for negatives in [20,500]:
        write_json(state,dict(pid=os.getpid(),status='running_extension',negatives=negatives,
                             remaining=[n for n in [20,500] if n>=negatives]))
        command=[sys.executable,str(ROOT/'run_topsequential.py'),'--datasets','mathoverflow',
                 '--math-negatives',str(negatives)]
        with log.open('a',encoding='utf-8') as stream:
            run=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,
                               creationflags=0x08000000 if sys.platform=='win32' else 0)
        if run.returncode:
            write_json(state,dict(pid=os.getpid(),status='failed',negatives=negatives,returncode=run.returncode));return
    run=subprocess.run([sys.executable,str(ROOT/'summarize_topsequential.py')],capture_output=True,text=True,
                        creationflags=0x08000000 if sys.platform=='win32' else 0)
    final=out/'manifest.json'
    complete=run.returncode==0 and final.exists() and json.loads(final.read_text()).get('completed') is True
    write_json(state,dict(pid=os.getpid(),status='completed' if complete else 'failed_summary',
                         returncode=run.returncode,summary_output=run.stdout,summary_error=run.stderr))


if __name__=='__main__':main()
