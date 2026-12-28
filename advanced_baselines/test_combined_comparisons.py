import csv,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import combined_comparisons as cc
import numpy as np


def fixture_panel(neg=0,source='CPU',model='A4'):
    p=cc.Panel('college',neg,model,source,[{'index':7,'T':7.},{'index':8,'T':8.}],{})
    for seed in cc.SEEDS:
        for index in (7,8):
            for state,count,pos in [('overall',30,3),('first',10,1),('repeat',20,2)]:
                pos=0 if index==7 else pos
                p.add(dict(seed=seed,state=state,T=float(index),AP=.2 if pos else np.nan,
                    Recall20=.5 if pos else np.nan,NDCG20=.4 if pos else np.nan,
                    ROC_AUC=.7 if pos else np.nan,Brier=.01,ECE10=.01,candidates=count,
                    positives=pos,weighted_prevalence=pos/count),index)
    return p


class CompletionAndBootstrapTests(unittest.TestCase):
    def test_incomplete_seed_window_is_not_complete(self):
        p=fixture_panel();self.assertTrue(p.is_complete())
        p.present[4,1,2]=False
        self.assertFalse(p.is_complete())
        self.assertFalse(cc.verify_same_panel(fixture_panel(),p)[0])

    def test_candidate_count_mismatch_blocks_join(self):
        a,b=fixture_panel(),fixture_panel(model='A1')
        b.values[0,1,1,6]+=1;b.values[0,1,0,6]+=1
        self.assertTrue(b.is_complete())
        ok,why=cc.verify_same_panel(a,b)
        self.assertFalse(ok);self.assertIn('counts',why)

    def test_external_sampled_panels_require_matching_hashes(self):
        a,b=fixture_panel(100),fixture_panel(100,'Deep','TGN')
        self.assertFalse(cc.verify_same_panel(a,b)[0])
        for seed in cc.SEEDS:
            for index in (7,8):a.hashes[seed,index]=b.hashes[seed,index]=f'{seed}/{index}'
        self.assertTrue(cc.verify_same_panel(a,b)[0])
        b.hashes[11,7]='different';self.assertFalse(cc.verify_same_panel(a,b)[0])

    def test_nan_windows_preserve_calendar_and_seed_equal_mean(self):
        d=np.array([[0.,np.nan,1.,np.nan],[.2,.2,.2,.2]])
        result=cc.vectorized_bootstrap(d,200,3,12)
        self.assertAlmostEqual(result['mean_AP_difference'],.35)
        self.assertEqual(result['calendar_windows_per_seed'],4)
        self.assertEqual(result['paired_valid_windows'],6)

    def test_duplicate_real_network_seeds_do_not_shrink_time_uncertainty(self):
        d=np.array([[0.,np.nan,.1,.8,.3,.2]])
        a=cc.vectorized_bootstrap(d,128,3,41)
        b=cc.vectorized_bootstrap(np.repeat(d,5,axis=0),128,3,41)
        self.assertAlmostEqual(a['lower95'],b['lower95'])
        self.assertAlmostEqual(a['upper95'],b['upper95'])

    def test_constant_paired_difference_and_undefined_resamples(self):
        d=np.full((5,20),np.nan);d[:,2]=.125
        result=cc.vectorized_bootstrap(d,1000,3,17)
        self.assertEqual(result['lower95'],.125);self.assertEqual(result['upper95'],.125)
        self.assertLess(result['effective_replicates'],result['bootstrap_attempts'])
        self.assertGreater(result['effective_replicates'],0)

    def test_complete_fixture_outputs_only_complete_methods_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'real_results'/'college';test=folder/'test';test.mkdir(parents=True)
            windows=[{'index':7,'T':7.,'H':1.,'split':'test'},{'index':8,'T':8.,'H':1.,'split':'test'}]
            (folder/'plan.json').write_text(json.dumps(windows),encoding='utf-8')
            (folder/'metadata.json').write_text(json.dumps({'sha256':'fixture'}),encoding='utf-8')
            (folder/'protocol.json').write_text('{}',encoding='utf-8')
            (root/'base3_topk_audit.json').write_text(json.dumps({'policy_version':2,'data_sha256':{'college':'fixture'},'datasets':{'college':[{'index':7,'changed':False},{'index':8,'changed':False}]}}),encoding='utf-8')
            for w in windows:
                rows=[]
                for model in cc.CPU_MODELS:
                    p=fixture_panel(model=model)
                    for si,seed in enumerate(cc.SEEDS):
                        for ri,state in enumerate(cc.STATES):
                            vals=p.values[si,w['index']-7,ri]
                            rows.append(dict(model=model,seed=seed,T=w['T'],state=state,negatives=0,protocol='full',**dict(zip(cc.METRICS,vals))))
                path=test/f"window{w['index']:04d}_neg0.csv"
                with path.open('w',newline='',encoding='utf-8-sig') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                path.with_suffix('.json').write_text(json.dumps({'T':w['T'],'completed_seeds':list(cc.SEEDS),'topKpolicy_version':2}),encoding='utf-8')
            with patch.object(sys,'argv',['combined','--root',str(root),'--bootstrap','32']):cc.main()
            out=root/'combined_results';status=json.loads((out/'completion.json').read_text())
            self.assertFalse(status['completed']);self.assertEqual(status['complete_method_panels'],27)
            self.assertEqual(status['summary_rows'],81);self.assertEqual(status['paired_rows'],78)
            self.assertEqual(status['bootstrap_recomputed'],78)
            before=(out/'paired_vs_A4.csv').read_bytes()
            with patch.object(sys,'argv',['combined','--root',str(root),'--bootstrap','32']):cc.main()
            status=json.loads((out/'completion.json').read_text())
            self.assertEqual(status['bootstrap_reused'],78);self.assertEqual(status['bootstrap_recomputed'],0)
            self.assertEqual(before,(out/'paired_vs_A4.csv').read_bytes())


if __name__=='__main__':unittest.main(verbosity=2)
