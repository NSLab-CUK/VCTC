import unittest
import run_experiments
import numpy as np
from triad_approximation import TriadApproximation,adjacency,connected_triples,states
from scalable_features import at

class TriadApproximationTests(unittest.TestCase):
    def test_connected_triples_are_uniform_population_enumeration(self):
        e=np.array([[0,1,0],[1,2,0],[2,1,0],[2,3,0],[3,0,0]],float)
        a=adjacency(e,0,1,4)
        triples,total=connected_triples(a,10000,np.random.default_rng(2))
        b=(a+a.T).toarray()>0
        expected={(u,v,w) for u in range(4) for v in range(4) for w in range(4)
                  if len({u,v,w})==3 and b[u,w] and b[v,w]}
        self.assertEqual(set(map(tuple,triples)),expected)
        self.assertEqual(total,len(expected))

    def test_sparse_aggregation_matches_explicit_mediator_votes(self):
        rng=np.random.default_rng(19)
        e=np.column_stack((rng.integers(0,8,300),rng.integers(0,8,300),np.sort(rng.uniform(0,8,300))))
        e=e[e[:,0]!=e[:,1]]
        model=TriadApproximation(e,7,1,8)
        p=np.array([(u,v) for u in range(8) for v in range(8) if u!=v])
        a=model.a.toarray();reference=[]
        for u,v in p:
            candidates=[w for w in range(8) if w not in (u,v) and (a[u,w] or a[w,u]) and (a[v,w] or a[w,v])]
            if candidates:
                labels=states(model.a,np.full(len(candidates),u),np.full(len(candidates),v),np.array(candidates))
                reference.append(model.probability[labels].mean())
            else:reference.append(model.fallback[int(a[u,v]+2*a[v,u])])
        np.testing.assert_allclose(model.score(p),reference,atol=1e-14)

    def test_future_exclusion(self):
        e=np.array([[0,1,0],[1,2,1],[0,2,2],[2,1,4]],float)
        a=TriadApproximation(e,3,1,3);b=TriadApproximation(e[:3],3,1,3)
        np.testing.assert_array_equal(a.transition_counts,b.transition_counts)
        np.testing.assert_array_equal(a.probability,b.probability)

if __name__=='__main__':unittest.main()
