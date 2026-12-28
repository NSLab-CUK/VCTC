"""Execute the small numerical/protocol suites and record actual outcomes."""
from pathlib import Path
import hashlib,json,sys,time,unittest
import run_experiments

ROOT=Path(__file__).resolve().parent

def flatten(suite):
    for test in suite:
        if isinstance(test,unittest.TestSuite):yield from flatten(test)
        else:yield test.id()

def main():
    suite=unittest.defaultTestLoader.discover(str(ROOT),pattern='test_*.py',top_level_dir=str(ROOT))
    names=list(flatten(suite));start=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    audit={'completed':True,'successful':result.wasSuccessful(),'tests_run':result.testsRun,
           'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
           'test_names':names,'seconds':time.perf_counter()-start,'python':sys.version,
           'test_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('test_*.py')},
           'core_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py') if not p.name.startswith('test_')}}
    (ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
