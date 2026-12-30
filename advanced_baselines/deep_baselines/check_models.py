"""Check imports, source compatibility, constructors and calendars without fitting or scoring."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one',choices=['TGN','TempME','DyGFormer','TPNet'])
    args = parser.parse_args()
    if args.one:
        from run import AuthorModel, rs, ROOT, np, torch
        import json
        # Use only the first two historical events to allocate a small constructor.
        # Compact the endpoint IDs. No forward pass or candidate generation.
        events,_ = rs.load_dataset('college')
        sample=events[:2].copy()
        sample[:,:2]=np.unique(sample[:,:2],return_inverse=True)[1].reshape(2,2)
        model=AuthorModel(args.one,sample,device='cpu')
        assert len(model.heads)==2
        if args.one=='TGN':
            for item in json.loads((ROOT/'workload.json').read_text('utf8')):
                events, meta = rs.load_dataset(item['dataset'])
                plan = rs.window_plan(events,meta['H'])
                have = [(r['index'],r['T']) for r in plan if r['split']=='test']
                want = [(r['window'],r['T']) for r in item['test_windows']]
                assert have==want, item['dataset']
                print('Checked calendar',item['dataset'],len(have))
        print('PASS constructor',args.one,'torch',torch.__version__,flush=True)
        return
    for model in ('TGN','TempME','TPNet','DyGFormer'):
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--one',model],check=True)

if __name__=='__main__':
    main()
