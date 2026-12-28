import itertools
import unittest

import numpy as np
from binned_reference import (binned_summaries,dense_binned_moments,moments_from_summaries,
                               compute_binned_features)
from mechanism_suite import (shuffle_completed_history_blocks,hard_candidate_mask,
                              panel_candidates,panel_features,cutoff_panel)
from vctc import kernel_matrix,compute_features


def stratified_selections(bins,observed):
    bins=np.asarray(bins);observed=np.asarray(observed)
    choices=[list(itertools.combinations(np.flatnonzero(bins==b),int(observed[bins==b].sum())))
             for b in np.unique(bins)]
    for pieces in itertools.product(*choices):
        x=np.zeros(len(bins))
        for selected in pieces: x[list(selected)]=1
        yield x


class MechanismTests(unittest.TestCase):
    def test_binned_general_covariance_and_scan_vs_complete_enumeration(self):
        rng=np.random.default_rng(519)
        for _ in range(30):
            s=np.sort(rng.integers(0,24,6)/4)
            t=np.sort(rng.integers(0,24,7)/4)
            K=kernel_matrix(s,t,6,4,1.2,2.5)
            ib,ob=np.floor(s/2),np.floor(t/2)
            x,y=rng.integers(0,2,len(s)),rng.integers(0,2,len(t))
            values=np.array([a@K@b for a in stratified_selections(ib,x)
                              for b in stratified_selections(ob,y)])
            dense=dense_binned_moments(K,ib,ob,x,y)
            summ=binned_summaries(s,t,6,4,1.2,2.5,2)
            a=np.bincount(summ['ig'],weights=x,minlength=len(summ['mg']))
            b=np.bincount(summ['jh'],weights=y,minlength=len(summ['nh']))
            scan=moments_from_summaries(summ,a,b)
            np.testing.assert_allclose(dense,[values.mean(),values.var()],atol=2e-13)
            np.testing.assert_allclose(scan,dense,atol=2e-13)

    def test_one_bin_matches_unstratified_graph(self):
        rng=np.random.default_rng(18)
        events=np.column_stack((rng.integers(0,6,80),rng.integers(0,6,80),
                                 rng.integers(0,50,80)/10))
        base=compute_features(events,5,5,3,1,2)
        binned=compute_binned_features(events,5,5,3,1,2,10,base_features=base)
        self.assertEqual(base.keys(),binned.keys())
        for pair in base:
            for field in ('C','mu','V','Q','D','Z'):
                self.assertAlmostEqual(base[pair][field],binned[pair][field],delta=1e-10)

    def test_fine_bins_are_degenerate_when_positions_are_singletons(self):
        s,t=np.array([.1,1.1,2.1]),np.array([.4,1.4,2.4])
        summ=binned_summaries(s,t,3,2,1,2,.1)
        x,y=np.array([1,0,1]),np.array([0,1,1])
        mu,var=moments_from_summaries(summ,x,y)
        self.assertEqual(var,0.)
        self.assertAlmostEqual(mu,float(x@kernel_matrix(s,t,3,2,1,2)@y))

    def test_shuffle_preserves_completed_block_edge_counts_and_future(self):
        events=np.array([[0,1,.1],[0,1,.3],[1,2,.8],[2,0,1.1],[0,2,1.9],
                         [2,1,2.1],[0,2,2.4],[1,0,2.7],[3,1,3.2]])
        a=shuffle_completed_history_blocks(events,2.5,1,43,window_start=0)
        np.testing.assert_array_equal(a[a[:,2]>=2],events[events[:,2]>=2])
        for block in (0,1):
            before=events[np.floor(events[:,2])==block]
            after=a[np.floor(a[:,2])==block]
            self.assertEqual(sorted(map(tuple,before[:,:2])),sorted(map(tuple,after[:,:2])))
            np.testing.assert_array_equal(np.sort(before[:,2]),np.sort(after[:,2]))
        np.testing.assert_array_equal(a,shuffle_completed_history_blocks(events,2.5,1,43,window_start=0))
        self.assertFalse(np.array_equal(a,events))

    def test_hard_negatives_retain_uncovered_positives(self):
        np.testing.assert_array_equal(hard_candidate_mask([1,1,0,0],[0,2,0,2]),[True,True,False,True])

    def test_panel_sampling_weights_reconstruct_risk_set_sizes(self):
        events=np.array([[0,1,.1],[1,2,.2],[2,3,.3],[0,1,2.1],[0,2,2.2],[4,0,2.3]])
        sample=panel_candidates(events,2,1,11,negative_budget=2)
        self.assertEqual(sample['known_positives'],2)
        self.assertEqual(sample['outside_known'],1)
        self.assertEqual(sample['weight'][sample['state']==1].sum(),3)
        self.assertEqual(sample['weight'][sample['state']==0].sum(),9)
        self.assertEqual(sample['y'].sum(),2)

    def test_shuffle_preserves_predictor_base_features(self):
        rng=np.random.default_rng(193)
        events=np.column_stack((rng.integers(0,5,40),rng.integers(0,5,40),rng.random(40)*4))
        events=events[events[:,0]!=events[:,1]]
        pairs=np.array([(u,v) for u in range(5) for v in range(5) if u!=v])
        original,_=panel_features(events,4,1,4,1,5,pairs)
        shuffled,_=panel_features(events,4,1,4,1,5,pairs,shuffle_seed=12)
        np.testing.assert_array_equal(original[:,:14],shuffled[:,:14])

    def test_panel_windows_are_complete_and_disjoint(self):
        plan=cutoff_panel(200,3,21)
        for split,lo,hi in [('train',0,120),('validation',120,160),('test',160,200)]:
            windows=[w for w in plan if w['split']==split]
            for i,w in enumerate(windows):
                self.assertGreaterEqual(w['T'],max(21,lo))
                self.assertLessEqual(w['T']+3,hi+1e-8)
                if i:self.assertGreaterEqual(w['T'],windows[i-1]['T']+3)


if __name__=='__main__': unittest.main(verbosity=2)
