import unittest
import real_suite as rs
import numpy as np
from scipy.linalg import inv
from scalable_features import WindowFeatures
from vctc import compute_features

class SparsePipelineTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(5)
        e=np.column_stack((rng.integers(0,7,100),rng.integers(0,7,100),np.sort(rng.uniform(0,20,100))))
        self.events=e[e[:,0]!=e[:,1]]
        self.pairs=np.array([(u,v) for u in range(7) for v in range(7) if u!=v])
    def test_sparse_reference_matches_local_core(self):
        f=WindowFeatures(self.events,18,10,5,2,6)
        b=compute_features(self.events,18,10,5,2,6)
        for key,val in f.stats(self.pairs).items():
            np.testing.assert_allclose(val,[b.get(tuple(p),{}).get(key,0) for p in self.pairs],rtol=1e-8,atol=1e-10)
    def test_sparse_katz_equals_dense_resolvent(self):
        f=WindowFeatures(self.events,18,10,5,2,6)
        A=f.B.toarray();beta=.5/A.sum(axis=1).max()
        expected=(inv(np.eye(7)-beta*A)-np.eye(7))[self.pairs[:,0],self.pairs[:,1]]
        np.testing.assert_allclose(f.scores(self.pairs)['Katz'],expected,atol=1e-10)
    def test_sample_weights_recover_risk_set(self):
        c=rs.sampled_training_candidates(self.events,18,1,11,min_negatives=4)
        full=list(rs.candidate_blocks(self.events,18,1))[0]
        for state in (0,1):
            np.testing.assert_allclose(c['weight'][c['state']==state].sum(),(full['state']==state).sum(),rtol=1e-6)
        self.assertEqual(c['y'].sum(),full['y'].sum())
    def test_block_metrics_equal_pilot_metrics(self):
        y=np.array([int(u%2==0 and v==3) for u,v in self.pairs])
        score=np.random.default_rng(2).random(len(y));weight=np.ones(len(y))
        a=rs.fast_metrics(y,score,self.pairs,weight,True)
        b=rs.pilot.metric_values(y,score,self.pairs,weight,True)
        for key in ('AP','ROC_AUC','Brier','Recall20','NDCG20'):self.assertAlmostEqual(a[key],b[key])
    def test_exact_grouped_metrics_with_ties_and_weights(self):
        rng=np.random.default_rng(17)
        y=rng.integers(0,2,len(self.pairs));score=rng.integers(0,4,len(y))/3
        weight=rng.uniform(.1,7,len(y))
        a=rs.fast_metrics(y,score,self.pairs,weight,True)
        b=rs.pilot.metric_values(y,score,self.pairs,weight,True)
        for key in ('AP','ROC_AUC','Brier','Recall20','NDCG20'):self.assertAlmostEqual(a[key],b[key])
        self.assertGreaterEqual(a['ECE10'],0);self.assertLessEqual(a['ECE10'],1)
    def test_empty_history_window_retains_full_history_state(self):
        f=WindowFeatures(self.events,40,7,3.5,1,3)
        self.assertEqual(f.Q.nnz,0)
        self.assertGreater(f.history.nnz,0)
        self.assertTrue(np.isfinite(f.matrix(self.pairs)).all())
    def test_candidates_freeze_known_nodes_before_cutoff(self):
        changed=np.concatenate((self.events,[[99,0,18.5]]))
        old=list(rs.candidate_blocks(self.events,18,1))[0]
        new=list(rs.candidate_blocks(changed,18,1))[0]
        np.testing.assert_array_equal(old['pairs'],new['pairs'])
        self.assertFalse((new['pairs']==99).any())
    def test_inactive_first_prototypes_are_exact(self):
        events=np.array([[1,0,0],[4,2,1],[2,3,39]],float)
        features={'max':WindowFeatures(events,40,30,15,1,3),'small':WindowFeatures(events,40,7,3.5,4,7)}
        pairs=np.array([[0,1],[0,4],[1,0],[0,2],[2,3]])
        state=np.array([0,0,1,0,1])
        matrices,mask=rs.shared_block_matrices(features,'max',pairs,state)
        np.testing.assert_array_equal(mask,[1,1,0,0,0])
        for gid,f in features.items():np.testing.assert_array_equal(matrices[gid],f.matrix(pairs))
        X=np.random.default_rng(4).normal(size=(100,11));y=np.arange(100)%2
        model=rs.LogisticRegression().fit(X,y);scaler=rs.StandardScaler().fit(X)
        prototype=np.zeros((2,11),np.float32);prototype[1,10]=1
        expected=model.predict_proba(scaler.transform(matrices['max'][mask,:11]))[:,1]
        actual=model.predict_proba(scaler.transform(prototype))[:,1][matrices['max'][mask,10].astype(int)]
        np.testing.assert_allclose(actual,expected,rtol=1e-14,atol=1e-14)

if __name__=='__main__':unittest.main(verbosity=2)
