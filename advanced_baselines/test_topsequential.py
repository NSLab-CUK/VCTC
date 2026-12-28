import unittest
from unittest import mock
from pathlib import Path
import tempfile
import numpy as np
from topsequential_adapter import Topology41,FEATURES,author_small_reference,temporal_features


class TopSequentialTests(unittest.TestCase):
    def test_all_41_columns_match_author_with_isolates(self):
        rng=np.random.default_rng(61)
        for active,n in [(8,8),(8,12),(10,18)]:
            for _ in range(100):
                A=np.zeros((n,n))
                upper=np.triu((rng.random((active,active))<.65).astype(float),1)
                A[:active,:active]=upper+upper.T
                singular=np.linalg.svd(A,compute_uv=False)
                idx=int(np.ceil(np.sqrt(n)))
                if idx+1<len(singular) and min(abs(singular[idx]-singular[idx-1]),abs(singular[idx]-singular[idx+1]))>1e-6:break
            edges=np.column_stack(np.nonzero(np.triu(A,1)))
            pairs=np.array([(u,v) for u in range(n) for v in range(n) if u!=v])
            ours=Topology41(edges,np.arange(n)).matrix(pairs)
            reference=author_small_reference(A,pairs)
            self.assertEqual(ours.shape[1],41)
            for col,name in enumerate(FEATURES):
                np.testing.assert_allclose(ours[:,col],reference[:,col],rtol=2e-6,atol=2e-8,
                                           equal_nan=True,err_msg=name)

    def test_threshold_ties_keep_complete_singular_subspace(self):
        # Triangle spectrum (2,-1,-1): cutoff includes both unit singular values.
        model=Topology41(np.array([[0,1],[1,2],[0,2]]),np.arange(3))
        pairs=np.array([[0,1],[1,2],[0,2]])
        X=model.matrix(pairs)
        self.assertEqual(model.rank_kept,3)
        np.testing.assert_allclose(X[:,FEATURES.index('svd_edges_approx')],np.ones(3),atol=1e-14)

    def test_history_only_and_three_snapshots(self):
        events=np.array([[0,1,.2],[1,2,.4],[2,0,1.2],[0,3,1.5],[3,2,2.1],
                         [4,1,3.0],[4,2,4.]])
        pairs=np.array([[0,2],[2,3]])
        full,_=temporal_features(events,3,1,pairs)
        past,_=temporal_features(events[events[:,2]<3],3,1,pairs)
        self.assertEqual(full.shape,(2,123))
        np.testing.assert_array_equal(full,past)

    def test_isolate_compression_is_exact(self):
        from run_topsequential import compressed_pairs,matrix
        models=[Topology41(np.array([[0,1],[1,2]]),np.arange(8)),
                Topology41(np.array([[1,3]]),np.arange(8)),
                Topology41(np.array([[0,2]]),np.arange(8))]
        pairs=np.array([(u,v) for u in range(8) for v in range(8) if u!=v])
        unique,inverse=compressed_pairs(models,pairs)
        np.testing.assert_allclose(matrix(models,pairs),matrix(models,unique)[inverse],atol=1e-12)

    def test_sampled_test_seed_matches_main_cpu(self):
        import run_topsequential as runner
        events=np.array([[i,(i+1)%30,i/100] for i in range(30)]+[[0,4,1.2],[3,1,1.3]],float)
        window=dict(index=17,T=1.,H=1.)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner,'ROOT',Path(tmp)):
            for seed in (11,22,33,44,55):
                actual=list(runner.test_candidate_blocks(events,window,1.,'sampled',seed,2,19))
                expected=list(runner.rs.candidate_blocks(events,1.,1.,'sampled',seed*100000+17,2,19))
                for key in ('pairs','y','state','weight'):
                    np.testing.assert_array_equal(np.concatenate([b[key] for b in actual]),
                                                  np.concatenate([b[key] for b in expected]))

    def test_canonical_test_cache_is_used_and_verified(self):
        import run_topsequential as runner
        events=np.array([[i,(i+1)%30,i/100] for i in range(30)]+[[0,4,1.2]],float)
        window=dict(index=17,T=1.,H=1.)
        blocks=list(runner.rs.candidate_blocks(events,1.,1.,'sampled',1100017,2))
        arrays={k:np.concatenate([b[k] for b in blocks]) for k in ('pairs','y','state','weight')}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runner,'ROOT',Path(tmp)):
            path=Path(tmp)/'real_results'/'mathoverflow'/'candidates'/'11'/'test_0017_neg2.npz'
            path.parent.mkdir(parents=True)
            np.savez(path,**arrays,T=1.,candidate_sha256=runner.rs.candidate_sha256(**arrays))
            with mock.patch.object(runner.rs,'candidate_blocks',side_effect=AssertionError('must read cache')):
                actual=list(runner.test_candidate_blocks(events,window,1.,'sampled',11,2))
            np.testing.assert_array_equal(actual[0]['pairs'],arrays['pairs'])
            np.savez(path,**arrays,T=1.,candidate_sha256='corrupted')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                list(runner.test_candidate_blocks(events,window,1.,'sampled',11,2))


if __name__=='__main__':unittest.main(verbosity=2)
