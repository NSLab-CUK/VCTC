"""Cross-check the frozen vectorization against the author's actual classes."""
import importlib.util
from pathlib import Path
import unittest
import run_experiments
import numpy as np
from advanced_baselines import FrozenBase3,bp_matrices
from scalable_features import at

class AdvancedBaselineTests(unittest.TestCase):
    def test_base3_matches_author_at_frozen_cutoff(self):
        path=Path(__file__).parent/'external'/'Base3'/'Base3.py'
        spec=importlib.util.spec_from_file_location('author_base3',path)
        author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
        rng=np.random.default_rng(734)
        h=np.column_stack((rng.integers(0,7,500),rng.integers(0,7,500),np.sort(rng.uniform(0,100,500))))
        h=h[h[:,0]!=h[:,1]];T=95.;past=h[h[:,2]<T];n=7
        fast=FrozenBase3(h,T,n,top_k=3)
        pt=author.PopTrack(n);pt.update_batch(past[:,1].astype(int))
        cm=author.tCoMem(co_occurrence_weight=1.)
        for u,v,t in past:cm.update(int(u),int(v),t*86400.)
        eb=author.edge_bank_time_window_memory(past[:,0],past[:,1],past[:,2]*86400.,'fixed',.1)
        pairs=np.array([(u,v) for u in range(n) for v in range(n) if u!=v])
        for method in ('multi_conf','uniform','EB_conf'):
            reference=[author.full_interpolated_score(u,v,T*86400.,eb,pt,pt.predict_batch(3),cm,method)
                       for u,v in pairs]
            np.testing.assert_allclose(fast.score(pairs,method),reference,rtol=1e-10,atol=1e-10)

    def test_future_cannot_change_base3(self):
        h=np.array([[0,1,0],[1,2,1],[0,2,2],[2,1,4]],float)
        p=np.array([[0,1],[0,2],[2,1]])
        np.testing.assert_array_equal(FrozenBase3(h,3,3).score(p),FrozenBase3(h[:3],3,3).score(p))

    def test_future_only_nodes_cannot_change_top_k_ties(self):
        past=np.array([[0,1,0],[2,1,1]],float)
        future=np.vstack((past,[[3,1,5]]))
        p=np.array([[0,2],[2,0]])
        np.testing.assert_array_equal(FrozenBase3(past,3,3,top_k=2).score(p),
                                      FrozenBase3(future,3,4,top_k=2).score(p))
        # Many equal positive counts: changing zero padding cannot change
        # which history-known nodes lie at the top-k boundary either.
        h=np.array([[u,(u+1)%12,float(u)] for u in range(12)])
        small=FrozenBase3(h,20,12,top_k=5)
        padded=FrozenBase3(np.vstack((h,[[99,1,30]])),20,100,top_k=5)
        np.testing.assert_array_equal(small.top,padded.top[:12])
        self.assertFalse(padded.top[12:].any())

    def test_bp_hand_computation_and_strict_ties(self):
        # One mediator: (0,3) and (1,4) are the only paths; one tied pair excluded.
        h=np.array([[0,2,0],[2,3,1],[1,2,2],[2,4,3],[2,4,2]],float)
        bp,pmi=bp_matrices(h,4,4,1,5)
        p=np.array([[0,3],[1,4],[0,4]])
        np.testing.assert_allclose(at(bp,p),[.5,.5,0])
        np.testing.assert_allclose(at(pmi,p),[.5,.5,0])

if __name__=='__main__':unittest.main()
