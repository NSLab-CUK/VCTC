"""Refresh audited results and compact artifacts; --once is the default.

--watch is a local, exclusive process for the already-authorized experiment
queues. It never starts training, repairs results, publishes, or sends messages.
Full local caches/checkpoints remain untouched and are excluded from archives.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,shutil,subprocess,sys,time,uuid,zipfile
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent
SEEDS={11,22,33,44,55}
CPU_MODELS={'A0','A1','A2','A3','A4','A5','A6','A6_tree','A7_poisson','CN','AA','RA','PA',
 'LocalPath','Katz','TemporalCN','TemporalRA','TemporalKatz','EdgeBank','EdgeBankWindow','Frequency',
 'Recency','Memory','Base3Frozen','BPProbability','BPPMI','TKDE_TriadApprox'}
DEEP_MODELS={'TGN','TempME','TPNet','DyGFormer'}
TOP_MODEL='TopSequential41_q3_u6_RF'
DATA_PANELS=(('college',0),('email',0),('mathoverflow',100),('mathoverflow',20),('mathoverflow',500))
EXCLUDED_SUFFIXES={'.npz','.npy','.pkl','.pickle','.pt','.pth','.ckpt','.h5','.hdf5','.zip',
 '.pyc','.pyd','.dll','.exe','.so','.dylib','.part','.tmp','.lock'}
PRUNED_DIRS={'_deps','__pycache__','.git','.matplotlib_cache','.cache','candidate_cache','qa_tmp',
 '.ipynb_checkpoints','rendered_pages','staging','logs','queue_logs','raw_seed_v1_archive'}
TEXT_SUFFIXES={'.py','.md','.txt','.csv','.tsv','.json','.jsonl','.yaml','.yml','.toml','.ini','.cfg',
 '.ps1','.sh','.bat','.r','.R','.tex','.bib','.bbl','.bst','.cls','.sty','.gitignore'}
PAPER_SUFFIXES=TEXT_SUFFIXES|{'.pdf','.png','.eps','.svg','.jpg','.jpeg'}
VOLATILE_NAMES={'progress.json','execution_status.json','queue_status.json','queue_state.json','report_status.json',
 'completion.json','incomplete_audit.json','incomplete_base3_repair.json','verification_audit.json'}

def now():return datetime.now(timezone.utc).isoformat()
def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default
def unique_temp(path):return path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.part')
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=unique_temp(path)
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

class ExclusiveLock:
    """OS-released byte/file lock: no PID races or stale-lock deletion."""
    def __init__(self,path):self.path=Path(path);self.stream=None
    def acquire(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);self.stream=self.path.open('a+b')
        if self.path.stat().st_size==0:self.stream.write(b'0');self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
        except OSError:self.stream.close();self.stream=None;return False
    def release(self):
        if self.stream is None:return
        self.stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
        self.stream.close();self.stream=None

def expected_panel_keys():
    return {(dataset,neg,model) for dataset,neg in DATA_PANELS for model in CPU_MODELS|DEEP_MODELS|{TOP_MODEL}}

def completion_gate(root,combined):
    """Require the complete registered workload, not queue liveness or totals alone."""
    root=Path(root);panels=(combined or {}).get('panels',[])
    test_windows={d:sum(w.get('split')=='test' for w in read_json(root/'real_results'/d/'plan.json',[]))
        for d in ('college','email','mathoverflow')}
    keys=[(p.get('dataset'),p.get('negatives'),p.get('model')) for p in panels]
    combined_ok=(bool(combined) and combined.get('completed') is True and len(keys)==160
        and set(combined.get('protocol',{}).get('seeds',[]))==SEEDS
        and len(set(keys))==160 and set(keys)==expected_panel_keys()
        and all(p.get('complete') is True and p.get('comparable_to_A4') is True
          and not p.get('issues')
          and p.get('observed_records',0)==p.get('required_records',-1)==15*test_windows.get(p.get('dataset'),0)>0
          and p.get('complete_windows',0)==p.get('required_windows',-1)==test_windows.get(p.get('dataset'),0)>0 for p in panels))
    cpu=[]
    for dataset in ('college','email','mathoverflow'):
        folder=root/'real_results'/dataset;plan=read_json(folder/'plan.json',[])
        expected=sum(w.get('split')=='test' for w in plan)*(3 if dataset=='mathoverflow' else 1)
        markers={stage:read_json(folder/f'completed_{stage}.json',{}) for stage in ('prepare','fit','evaluate','base3_repair','summarize')}
        repair=markers['base3_repair']
        complete=(expected>0 and all(m.get('completed') is True for m in markers.values())
            and repair.get('topKpolicy_version')==2 and repair.get('expected_windows')==expected
            and repair.get('observed_windows')==expected and not repair.get('missing'))
        cpu.append(dict(dataset=dataset,complete=complete,expected_protocol_windows=expected,
            stages={s:m.get('completed') is True for s,m in markers.items()},base3_policy=repair.get('topKpolicy_version')))
    mechanism=read_json(root/'mechanism_results'/'manifest.json',{})
    registered=mechanism.get('expected_files',[])
    actual_configurations=sum((root/'mechanism_results'/p).is_file() for p in registered)
    scale_paths=[root/'mechanism_results'/'scaling'/f'{d}_{fraction:g}_seed{seed}.json'
        for d in ('collegemsg','email','mathoverflow') for fraction in (.1,.25,.5,1.) for seed in sorted(SEEDS)]
    valid_scales=0
    for path in scale_paths:
        item=read_json(path,{})
        if item.get('cutoff_rule')=='time of the 80th event percentile' and len(item.get('candidate_timings',[]))==3 and all(r.get('finite') is True for r in item['candidate_timings']):valid_scales+=1
    mechanism_ok=(mechanism.get('completed') is True and mechanism.get('observed_final_configurations')==175
        and mechanism.get('expected_configurations')==175 and len(registered)==175 and len(set(registered))==175
        and actual_configurations==175 and mechanism.get('expected_scaling_workers')==60
        and mechanism.get('observed_scaling_workers')==60 and valid_scales==60
        and not mechanism.get('missing') and not mechanism.get('invalid_protocol'))
    top=read_json(root/'topsequential_results'/'manifest.json',{})
    coverage=top.get('coverage',[])
    top_ok=(top.get('completed') is True and top.get('expected_test_windows')==399
        and top.get('observed_test_windows')==399 and top.get('candidate_protocol_version')==2
        and set(top.get('seeds',[]))==SEEDS and len(coverage)==5
        and all(c.get('complete') is True and c.get('observed_test_windows')==c.get('expected_test_windows') for c in coverage)
        and not top.get('invalid_files'))
    primary_deep=sum(p.get('complete') is True and p.get('source')=='Deep' and p.get('negatives') in (0,100) for p in panels)
    sensitivity_deep=sum(p.get('complete') is True and p.get('source')=='Deep' and p.get('negatives') in (20,500) for p in panels)
    return dict(complete=combined_ok and all(c['complete'] for c in cpu) and mechanism_ok and top_ok
        and primary_deep==12 and sensitivity_deep==8,
        combined=dict(complete=combined_ok,comparable_panels=sum(p.get('comparable_to_A4') is True for p in panels),required_panels=160),
        cpu=cpu,mechanism=dict(complete=mechanism_ok,configurations=actual_configurations,required_configurations=175,
            scaling_workers=valid_scales,required_scaling_workers=60),
        topsequential=dict(complete=top_ok,observed_windows=sum(p.get('complete_windows',0) for p in panels if p.get('source')=='TopSequential'),
            final_manifest_present=bool(top),required_windows=399),
        deep=dict(primary_complete=primary_deep,primary_required=12,sensitivity_complete=sensitivity_deep,sensitivity_required=8))

def command(command_line,label,logs,timeout=900):
    path=logs/(label+'.log');path.parent.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    record=dict(label=label,command=list(map(str,command_line)),started_utc=now(),log=str(path))
    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
    environment.pop('DEEP_SYSTEM_ENV',None)
    try:
        with path.open('wb') as stream:
            result=subprocess.run(command_line,cwd=WORKSPACE,stdout=stream,stderr=subprocess.STDOUT,
                env=environment,timeout=timeout,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        record.update(returncode=result.returncode,success=result.returncode==0)
    except (OSError,subprocess.TimeoutExpired) as error:record.update(returncode=None,success=False,error=str(error))
    record['seconds']=time.perf_counter()-started;return record

def refresh_summaries(logs):
    records=[]
    def run(script,*arguments):
        result=command([sys.executable,str(ROOT/script),*map(str,arguments)],Path(script).stem+('_'+str(arguments[1]) if len(arguments)>1 and arguments[0]=='--dataset' else ''),logs)
        records.append(result);return result['success']
    run('deep_baselines/summarize.py')
    run('combined_comparisons.py')
    combined=read_json(ROOT/'combined_results'/'completion.json',{})
    panels=combined.get('panels',[])
    cpu_queue=read_json(ROOT/'real_results'/'queue_status.json',{})
    for dataset in ('college','email','mathoverflow'):
        selected=[p for p in panels if p.get('dataset')==dataset and p.get('source')=='CPU']
        repair=read_json(ROOT/'real_results'/dataset/'completed_base3_repair.json',{})
        expected=81 if dataset=='mathoverflow' else 27
        if cpu_queue.get('status') not in ('running','failed') and len(selected)==expected and all(p.get('complete') is True for p in selected) and repair.get('completed') is True and repair.get('topKpolicy_version')==2:
            summary=ROOT/'real_results'/dataset/'summary.csv'
            latest=max((p.stat().st_mtime_ns for p in (summary.parent/'test').glob('*.csv')),default=0)
            if not summary.exists() or summary.stat().st_mtime_ns<latest:run('real_suite.py','--dataset',dataset,'--stage','summarize')
    top=[p for p in panels if p.get('source')=='TopSequential']
    top_queue=read_json(ROOT/'topsequential_results'/'queue_state.json',{})
    if top_queue.get('status','completed')=='completed' and len(top)==5 and all(p.get('complete') is True for p in top):
        if not read_json(ROOT/'topsequential_results'/'manifest.json',{}).get('completed'):run('summarize_topsequential.py')
    # The mechanism suite has its own completed 175+60 manifest. Never call its
    # augmentation/training stages from an artifact refresh process.
    run('report_results.py','--skip-plots')
    return records,combined

def generated_fingerprint():
    files=sorted((WORKSPACE/'paper'/'generated').glob('*.tex'));h=hashlib.sha256()
    for path in files:h.update(path.name.encode());h.update(path.read_bytes())
    return h.hexdigest()

def latex_input_fingerprint():
    paper=WORKSPACE/'paper';h=hashlib.sha256()
    for path in sorted(paper.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(paper)
        if path.suffix.lower() in {'.tex','.bib','.cls','.bst','.sty','.eps'} or (rel.parts[0] in ('figures','Definitions') and path.suffix.lower() in {'.pdf','.png','.jpg','.svg'}):
            h.update(rel.as_posix().encode());h.update(path.read_bytes())
    return h.hexdigest()

def inspect_pdf(path,logs):
    if not path.exists():return dict(exists=False,valid=False)
    with path.open('rb') as stream:
        header=stream.read(5);stream.seek(max(0,path.stat().st_size-1024));tail=stream.read()
    result=dict(exists=True,valid=header==b'%PDF-' and b'%%EOF' in tail,sha256=digest(path),bytes=path.stat().st_size)
    pdfinfo=shutil.which('pdfinfo')
    if pdfinfo:
        record=command([pdfinfo,str(path)],'pdfinfo',logs,120);text=(logs/'pdfinfo.log').read_text(encoding='utf-8',errors='replace')
        match=re.search(r'^Pages:\s*(\d+)',text,re.M);result.update(pdfinfo=record,pages=int(match.group(1)) if match else None)
        result['valid']=result['valid'] and record['success'] and bool(match)
    return result

def compile_and_render(state,generated_hash,args,logs):
    previous=state.get('last_successful_build',{});source_hash=latex_input_fingerprint()
    changed=previous.get('generated_sha256')!=generated_hash or previous.get('source_sha256')!=source_hash
    result=dict(requested=changed,skipped=args.no_build or not changed,generated_sha256=generated_hash,
        source_sha256=source_hash,current=False,visual_qa_performed=False,visual_qa_note='Raster rendering and compiler checks are automated; no new human or model visual inspection is claimed.')
    pdf=WORKSPACE/'paper'/'mathematics.pdf'
    if changed and not args.no_build:
        shell=shutil.which('pwsh') or shutil.which('powershell')
        if not shell:result['error']='PowerShell executable unavailable';return result
        build=command([shell,'-NoProfile','-File',str(WORKSPACE/'paper'/'build.ps1')],'latex_build',logs,900)
        result['build']=build
        latex=(WORKSPACE/'paper'/'mathematics.log').read_text(encoding='utf-8',errors='replace') if (WORKSPACE/'paper'/'mathematics.log').exists() else ''
        patterns={'overfull':r'Overfull \\[hv]box','missing_character':r'Missing character:',
            'undefined_reference':r'(?:Reference|Citation).*undefined|There were undefined references','fatal':r'Fatal error|Emergency stop'}
        result['compile_checks']={name:re.findall(pattern,latex,re.I) for name,pattern in patterns.items()}
        result['compile_clean']=build['success'] and bool(latex) and not any(result['compile_checks'].values())
        info=inspect_pdf(pdf,logs);result['pdf']=info
        if build['success'] and info.get('valid'):
            renderer=shutil.which('pdftoppm')
            render_dir=ROOT/'finalization'/'rendered_pages'/info['sha256'][:16]
            render_dir.mkdir(parents=True,exist_ok=True)
            if renderer:
                rendering=command([renderer,'-r','96','-png',str(pdf),str(render_dir/'page')],'pdf_render',logs,900)
                count=len(list(render_dir.glob('page-*.png')))
                result['render']=dict(**rendering,rendered_pages=count,expected_pages=info.get('pages'),output_directory=str(render_dir),
                    complete=rendering['success'] and count==info.get('pages'))
            else:result['render']=dict(complete=False,error='pdftoppm unavailable')
            result['current']=latex_input_fingerprint()==source_hash
            if result['current']:state['last_successful_build']={**result,'completed_utc':now()}
            else:result['error']='LaTeX inputs changed during compilation; rebuild required'
    elif not changed:
        result={**previous,'requested':False,'skipped':True}
        result['current']=pdf.exists() and digest(pdf)==previous.get('pdf',{}).get('sha256')
    else:result['pdf']=inspect_pdf(pdf,logs);result['reason']='--no-build: generated TeX has not been compiled by this finalizer'
    if result.get('current'):
        target=WORKSPACE/'VCTC_Mathematics_Manuscript.pdf';temporary=unique_temp(target)
        shutil.copyfile(pdf,temporary)
        if digest(temporary)!=result['pdf']['sha256']:temporary.unlink();raise RuntimeError('PDF changed during atomic delivery copy')
        os.replace(temporary,target);result['delivered_copy']=str(target)
    return result

def include_file(path,workspace):
    if not path.resolve().is_relative_to(workspace.resolve()):return False
    relative=path.relative_to(workspace);parts=relative.parts;lower=[p.lower() for p in parts]
    if any(p in PRUNED_DIRS or p.startswith('.') and p!='.gitignore' for p in parts[:-1]):return False
    if any('superseded' in p or 'excluded' in p or 'archived_invalid' in p for p in lower):return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES or '.part' in path.name or '.tmp' in path.name:return False
    if path.suffix.lower()=='.csv' and path.name.startswith('window'):
        # A worker commits its JSON sidecar only after completing this CSV.
        if ('real_results' in parts and 'test' in parts) or ('deep_baselines' in parts and 'results' in parts):
            sidecar=read_json(path.with_suffix('.json'))
            if not isinstance(sidecar,dict):return False
            if 'real_results' in parts and set(sidecar.get('completed_seeds',[]))!=SEEDS:return False
    if parts[0]=='paper':return path.suffix.lower() in PAPER_SUFFIXES or path.name.lower().startswith(('license','copying','notice'))
    if parts[0]!='simulation':return path.name in ('README.md','VCTC_Mathematics_Manuscript.pdf')
    if path.suffix.lower()=='.gz':return parts[1]=='data' and path.name.endswith('.txt.gz')
    vendor='vendor' in lower or 'external' in lower
    if vendor:
        return path.suffix.lower() in {'.py','.md','.json','.yaml','.yml','.toml','.cfg','.ini','.sh','.ps1','.bat'} or path.name.lower().startswith(('license','copying','notice','requirements','readme'))
    if path.suffix.lower()=='.log':return 'finalization' in lower and 'build_logs' in lower
    if path.name in ('state.json','lock_owner.json','archive_checksums.json') and 'finalization' in lower:return False
    return path.suffix.lower() in TEXT_SUFFIXES or path.name.lower().startswith(('license','copying','notice'))

def inventory(workspace):
    paths=[]
    for start in (workspace/'paper',workspace/'simulation'):
        for folder,directories,files in os.walk(start):
            directories[:]=[d for d in directories if d not in PRUNED_DIRS and not d.startswith('.')]
            for name in files:
                path=Path(folder)/name
                if include_file(path,workspace):paths.append(path)
    for name in ('README.md','VCTC_Mathematics_Manuscript.pdf'):
        if (workspace/name).exists():paths.append(workspace/name)
    return sorted(paths)

def snapshot_inputs(paths,workspace):
    """Freeze small, actively refreshed text evidence before writing either ZIP."""
    snapshots={};hashes={};retained=[];omitted=[]
    for path in paths:
        relative=path.relative_to(workspace).as_posix()
        if path.suffix.lower() in {'.json','.csv','.tsv','.jsonl'}:
            for attempt in range(4):
                try:
                    before=path.stat();data=path.read_bytes();after=path.stat()
                    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('file changed during snapshot')
                    if path.suffix.lower()=='.json':json.loads(data.decode('utf-8-sig'))
                    break
                except (OSError,ValueError) as error:
                    if attempt==3:
                        if path.name in VOLATILE_NAMES:
                            omitted.append(dict(path=relative,reason=str(error)));data=None;break
                        raise RuntimeError(f'Cannot snapshot evidence {relative}: {error}') from error
                    time.sleep(.05)
            if data is None:continue
            snapshots[relative]=data;hashes[relative]=hashlib.sha256(data).hexdigest()
        else:hashes[relative]=digest(path)
        retained.append(path)
    return retained,snapshots,hashes,omitted

def make_archive(target,paths,manifest_bytes,expected_hashes,workspace,snapshots=None):
    snapshots=snapshots or {}
    temporary=unique_temp(target)
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
            for path in paths:
                relative=path.relative_to(workspace).as_posix()
                if relative in snapshots:archive.writestr(relative,snapshots[relative])
                else:
                    before=path.stat()
                    archive.write(path,relative);after=path.stat()
                    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError(f'Live file changed while packaging: {relative}')
            archive.writestr('delivery_manifest.json',manifest_bytes)
        with zipfile.ZipFile(temporary) as archive:
            bad=archive.testzip()
            if bad:raise RuntimeError(f'Archive CRC check failed: {bad}')
            for item in archive.infolist():
                if item.filename=='delivery_manifest.json':continue
                h=hashlib.sha256()
                with archive.open(item) as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
                if h.hexdigest()!=expected_hashes[item.filename]:raise RuntimeError(f'File changed after inventory: {item.filename}')
        os.replace(temporary,target)
        return dict(path=target.name,bytes=target.stat().st_size,sha256=digest(target),entries=len(paths)+1,crc_verified=True,all_payload_hashes_verified=True)
    finally:
        if temporary.exists():temporary.unlink()

def cycle(args,state):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    logs=ROOT/'finalization'/'build_logs'/stamp
    records,combined=refresh_summaries(logs);gates=completion_gate(ROOT,combined)
    generated_hash=generated_fingerprint();pdf=compile_and_render(state,generated_hash,args,logs)
    commands_ok=all(r['success'] for r in records)
    artifact_ready=pdf.get('current') and pdf.get('compile_clean') and pdf.get('render',{}).get('complete')
    complete=bool(gates['complete'] and commands_ok and artifact_ready)
    paths,snapshots,hashes,omitted=snapshot_inputs(inventory(WORKSPACE),WORKSPACE)
    manifest=dict(schema_version=2,updated_utc=now(),target='Mathematics (MDPI)',language='English',
        complete=complete,experiments_complete=gates['complete'],status='experiments and automated artifacts complete' if complete else 'in_progress',
        publication_ready=False,publication_note='The authors still need to complete their disclosures, approve the manuscript, and check the final layout before submission.',
        completion_gate=gates,summary_commands=records,pdf=pdf,
        verification_audit=read_json(ROOT/'verification_audit.json',{}),
        packaging=dict(policy='Compact source and actual text metrics/configuration/provenance snapshot; full local caches are preserved.',
            excluded=['dependencies','NPZ/NPY/PKL/PT checkpoints and caches','vendor archives and media','superseded/invalid artifacts','live worker logs'],
            archive_checksum_record='simulation/finalization/archive_checksums.json',
            omitted_unstable_status_files=omitted,
            old_complete_archive='VCTC_Mathematics_Complete.zip is intentionally untouched'),
        files=hashes)
    manifest_bytes=json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False).encode('utf-8')
    archives=[]
    try:
        latex=[p for p in paths if p.relative_to(WORKSPACE).parts[0]=='paper']
        archives.append(make_archive(WORKSPACE/'VCTC_Mathematics_LaTeX.zip',latex,manifest_bytes,hashes,WORKSPACE,snapshots))
        archives.append(make_archive(WORKSPACE/'VCTC_Mathematics_Reproducibility.zip',paths,manifest_bytes,hashes,WORKSPACE,snapshots))
        atomic_json(WORKSPACE/'delivery_manifest.json',manifest)
        atomic_json(ROOT/'finalization'/'archive_checksums.json',dict(updated_utc=now(),manifest_sha256=digest(WORKSPACE/'delivery_manifest.json'),archives=archives))
        state.update(last_cycle_utc=now(),complete=complete,last_generated_sha256=generated_hash,last_artifacts=archives,last_error=None)
    except Exception as error:
        manifest.update(complete=False,status='in_progress',packaging_error=str(error));atomic_json(WORKSPACE/'delivery_manifest.json',manifest)
        state.update(last_cycle_utc=now(),complete=False,last_error=str(error));complete=False
    atomic_json(ROOT/'finalization'/'state.json',state)
    print(json.dumps(dict(updated_utc=now(),complete=complete,experiments_complete=gates['complete'],
        comparable_panels=gates['combined']['comparable_panels'],required_panels=160,archives=[a['path'] for a in archives],error=state.get('last_error'))),flush=True)
    return complete

def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--once',action='store_true');mode.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=float,default=300);parser.add_argument('--no-build',action='store_true')
    args=parser.parse_args()
    if args.interval<30:parser.error('--interval must be at least 30 seconds')
    folder=ROOT/'finalization';folder.mkdir(exist_ok=True);lock=ExclusiveLock(folder/'finalizer.lock')
    if not lock.acquire():print(json.dumps(dict(status='skipped',reason='another finalizer/watch process holds the exclusive lock')));return 0
    atomic_json(folder/'lock_owner.json',dict(pid=os.getpid(),started_utc=now(),watch=args.watch,interval=args.interval))
    state=read_json(folder/'state.json',{})
    try:
        while True:
            try:complete=cycle(args,state)
            except Exception as error:
                complete=False;state.update(complete=False,last_error=str(error),last_cycle_utc=now())
                atomic_json(folder/'state.json',state)
                old=read_json(WORKSPACE/'delivery_manifest.json',{})
                old.update(complete=False,status='in_progress',finalizer_error=str(error),updated_utc=now());atomic_json(WORKSPACE/'delivery_manifest.json',old)
                print(json.dumps(dict(status='in_progress',error=str(error))),flush=True)
            if not args.watch or complete:return 0 if not state.get('last_error') else 1
            time.sleep(args.interval)
    finally:lock.release()

if __name__=='__main__':raise SystemExit(main())
