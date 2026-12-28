"""Completion evidence and atomic packaging tests, isolated from live workers."""
import copy
import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path
import finalize_experiments as f


class FinalizerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.workspace=Path(self.temp.name)
        self.root=self.workspace/'simulation';self.root.mkdir()

    def tearDown(self):self.temp.cleanup()

    def fixture(self):
        for dataset,n in [('college',38),('email',160),('mathoverflow',67)]:
            folder=self.root/'real_results'/dataset
            f.atomic_json(folder/'plan.json',[{'split':'test','index':i} for i in range(n)])
            for stage in ('prepare','fit','evaluate','base3_repair','summarize'):
                marker={'completed':True}
                if stage=='base3_repair':marker.update(topKpolicy_version=2,expected_windows=n*(3 if dataset=='mathoverflow' else 1),observed_windows=n*(3 if dataset=='mathoverflow' else 1),missing=[])
                f.atomic_json(folder/f'completed_{stage}.json',marker)
        files=[f'configs/{i}.json' for i in range(175)]
        for name in files:f.atomic_json(self.root/'mechanism_results'/name,{})
        f.atomic_json(self.root/'mechanism_results'/'manifest.json',dict(completed=True,
            expected_configurations=175,observed_final_configurations=175,expected_scaling_workers=60,
            observed_scaling_workers=60,expected_files=files,missing=[],invalid_protocol=[]))
        for dataset in ('collegemsg','email','mathoverflow'):
            for frac in (.1,.25,.5,1.):
                for seed in f.SEEDS:
                    f.atomic_json(self.root/'mechanism_results'/'scaling'/f'{dataset}_{frac:g}_seed{seed}.json',
                        dict(cutoff_rule='time of the 80th event percentile',candidate_timings=[{'finite':True}]*3))
        f.atomic_json(self.root/'topsequential_results'/'manifest.json',dict(completed=True,
            expected_test_windows=399,observed_test_windows=399,candidate_protocol_version=2,seeds=sorted(f.SEEDS),
            coverage=[dict(complete=True,observed_test_windows=n,expected_test_windows=n) for n in (38,160,67,67,67)],invalid_files=[]))
        panels=[]
        for dataset,neg,model in sorted(f.expected_panel_keys()):
            n={'college':38,'email':160,'mathoverflow':67}[dataset]
            panels.append(dict(dataset=dataset,negatives=neg,model=model,
                source='CPU' if model in f.CPU_MODELS else 'Deep' if model in f.DEEP_MODELS else 'TopSequential',
                complete=True,comparable_to_A4=True,observed_records=n*15,required_records=n*15,
                complete_windows=n,required_windows=n))
        return {'completed':True,'panels':panels,'protocol':{'seeds':sorted(f.SEEDS)}}

    def test_strict_complete_fixture_and_no_count_only_gate(self):
        combined=self.fixture()
        self.assertTrue(f.completion_gate(self.root,combined)['complete'])
        wrong=copy.deepcopy(combined);wrong['panels'][-1]=wrong['panels'][0]
        self.assertFalse(f.completion_gate(self.root,wrong)['complete'])
        wrong=copy.deepcopy(combined);wrong['panels'][0]['comparable_to_A4']=False
        self.assertFalse(f.completion_gate(self.root,wrong)['complete'])
        wrong=copy.deepcopy(combined);wrong['panels'][0]['observed_records']-=3
        self.assertFalse(f.completion_gate(self.root,wrong)['complete'])
        wrong=copy.deepcopy(combined);wrong['protocol']['seeds']=[11]
        self.assertFalse(f.completion_gate(self.root,wrong)['complete'])

    def test_stale_base3_and_missing_scale_block_completion(self):
        combined=self.fixture()
        path=self.root/'real_results'/'college'/'completed_base3_repair.json'
        marker=f.read_json(path);marker['topKpolicy_version']=1;f.atomic_json(path,marker)
        self.assertFalse(f.completion_gate(self.root,combined)['complete'])
        marker['topKpolicy_version']=2;f.atomic_json(path,marker)
        (self.root/'mechanism_results'/'scaling'/'email_0.25_seed22.json').unlink()
        self.assertFalse(f.completion_gate(self.root,combined)['complete'])

    def test_exclusive_lock_releases_without_deleting_file(self):
        path=self.root/'finalization'/'finalizer.lock'
        first=f.ExclusiveLock(path);second=f.ExclusiveLock(path)
        self.assertTrue(first.acquire())
        manifest=self.workspace/'delivery_manifest.json';f.atomic_json(manifest,{'complete':False,'sentinel':'unchanged'})
        before=manifest.read_bytes()
        try:
            self.assertFalse(second.acquire())
            with patch.object(f,'ROOT',self.root),patch.object(f,'WORKSPACE',self.workspace),patch.object(f.sys,'argv',['finalize_experiments.py','--once']),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(f.main(),0)
            self.assertEqual(manifest.read_bytes(),before)
            self.assertFalse((self.root/'finalization'/'lock_owner.json').exists())
        finally:first.release()
        self.assertTrue(second.acquire());second.release()

    def test_compact_package_keeps_author_code_licenses_and_raw_data(self):
        keep=['simulation/deep_baselines/vendor/TGN/model/model.py','simulation/external/base3/LICENSE',
            'simulation/data/email.txt.gz','paper/figures/comparison.pdf','paper/sections/theory.tex']
        omit=['simulation/_deps/numpy/__init__.py','simulation/deep_baselines/results/x/best.pt',
            'simulation/real_results/college/candidates/11/0001.npz','simulation/deep_baselines/vendor/TGN.zip',
            'simulation/deep_baselines/vendor/TGN/media/figure.png','simulation/topsequential_results/excluded_old/a.json',
            'simulation/topsequential_results/mathoverflow/raw_seed_v1_archive/238.json',
            'simulation/finalization/rendered_pages/x/page-01.png']
        for name in keep+omit:
            path=self.workspace/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'x')
        for name in keep:self.assertTrue(f.include_file(self.workspace/name,self.workspace),name)
        for name in omit:self.assertFalse(f.include_file(self.workspace/name,self.workspace),name)

    def test_uncommitted_window_csv_is_not_packaged(self):
        path=self.root/'real_results'/'college'/'test'/'window0124_neg0.csv'
        path.parent.mkdir(parents=True);path.write_text('metric\n1\n')
        self.assertFalse(f.include_file(path,self.workspace))
        f.atomic_json(path.with_suffix('.json'),{'completed_seeds':[11]})
        self.assertFalse(f.include_file(path,self.workspace))
        f.atomic_json(path.with_suffix('.json'),{'completed_seeds':sorted(f.SEEDS)})
        self.assertTrue(f.include_file(path,self.workspace))

    def test_snapshots_remain_coherent_after_live_json_changes(self):
        path=self.root/'progress.json';f.atomic_json(path,{'stage':1})
        paths,snapshots,hashes,omitted=f.snapshot_inputs([path],self.workspace)
        f.atomic_json(path,{'stage':2})
        target=self.workspace/'snapshot.zip'
        record=f.make_archive(target,paths,b'{"complete":false}',hashes,self.workspace,snapshots)
        self.assertTrue(record['all_payload_hashes_verified']);self.assertEqual(omitted,[])
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(json.loads(archive.read('simulation/progress.json')),{'stage':1})
            self.assertFalse(json.loads(archive.read('delivery_manifest.json'))['complete'])

    def test_failed_archive_validation_preserves_existing_delivery(self):
        path=self.root/'code.py';path.write_text('print(1)\n')
        target=self.workspace/'delivery.zip';target.write_bytes(b'previous complete artifact')
        before=target.read_bytes();hashes={'simulation/code.py':f.digest(path)}
        path.write_text('print(2)\n')
        with self.assertRaises(RuntimeError):f.make_archive(target,[path],b'{}',hashes,self.workspace)
        self.assertEqual(target.read_bytes(),before)
        self.assertEqual(list(self.workspace.glob('*.part')),[])


if __name__=='__main__':unittest.main()
