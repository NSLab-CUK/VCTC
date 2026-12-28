"""Explicit TKDE-inspired approximation, NOT a reproduction of Qiu et al.

The accessible abstract describes snapshot triad transitions and aggregation
of triad influences. The full algorithm was unavailable; the user explicitly
authorized an approximation. Our completely specified variant uses six
history-only H-wide snapshots and 64 labelled directed triad states. Five
one-step transition tables are pooled. At each historical step, up to 100000
ordered (u,w,v) triples whose mediator is adjacent to both endpoints are
sampled uniformly without replacement. Sampling uses only the earlier graph.
The smoothed plug-in rate for the next u->v edge is shrunk by five pseudo-trials
toward the exact historical dyad-state transition rate. At forecast T,
these rates are averaged over current shared adjacent mediators;
unsupported pairs use that dyad-state rate. There is no future-window update.

State bits: uv, vu, uw, wu, vw, wv (least significant first).
All formulas, sampling counts and deviations are deliberately explicit.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse as sp
from scalable_features import at,coo


def adjacency(events,lo,hi,n):
    e=events[(events[:,2]>=lo)&(events[:,2]<hi)]
    a=coo(np.ones(len(e)),e[:,0].astype(int),e[:,1].astype(int),n)
    a.data[:]=1
    a.setdiag(0);a.eliminate_zeros()
    return a


def states(a,u,v,w):
    return (at(a,np.column_stack((u,v))).astype(int)
        +2*at(a,np.column_stack((v,u))).astype(int)
        +4*at(a,np.column_stack((u,w))).astype(int)
        +8*at(a,np.column_stack((w,u))).astype(int)
        +16*at(a,np.column_stack((v,w))).astype(int)
        +32*at(a,np.column_stack((w,v))).astype(int))


def connected_triples(a,limit,rng):
    b=(a+a.T).tocsr();b.data[:]=1
    degree=np.diff(b.indptr).astype(np.int64)
    opportunities=degree*(degree-1);ends=np.cumsum(opportunities)
    total=int(ends[-1]) if len(ends) else 0
    if not total:return np.empty((0,3),int),0
    ids=np.arange(total) if total<=limit else np.sort(rng.choice(total,limit,replace=False))
    w=np.searchsorted(ends,ids,side='right')
    starts=np.r_[0,ends[:-1]]
    index=ids-starts[w];d=degree[w]
    left=index//(d-1);right=index%(d-1);right+=right>=left
    u=b.indices[b.indptr[w]+left];v=b.indices[b.indptr[w]+right]
    return np.column_stack((u,v,w)),total


class TriadApproximation:
    def __init__(self,events,T,H,n_nodes,max_triples=100000,prior_strength=5.):
        history=events[events[:,2]<T]
        known=np.unique(history[:,:2]).astype(int);nknown=len(known)
        graphs=[adjacency(history,T-(6-j)*H,T-(5-j)*H,n_nodes) for j in range(6)]
        counts=np.zeros((64,64));dyad_count=np.zeros(4);dyad_yes=np.zeros(4)
        audits=[];rng=np.random.default_rng(20261031)
        for before,after in zip(graphs[:-1],graphs[1:]):
            # Every legal ordered known-node pair contributes to the fallback.
            union=(before+before.T+after).tocoo()
            unionkeys=np.unique(union.row.astype(np.int64)*n_nodes+union.col)
            pairs=np.column_stack((unionkeys//n_nodes,unionkeys%n_nodes))
            old=at(before,pairs).astype(int)+2*at(before,pairs[:,::-1]).astype(int)
            yes=at(after,pairs)
            dyad_count+=np.bincount(old,minlength=4)
            dyad_count[0]+=nknown*(nknown-1)-len(pairs)
            dyad_yes+=np.bincount(old,weights=yes,minlength=4)
            triples,total=connected_triples(before,max_triples,rng)
            if len(triples):
                u,v,w=triples.T
                oldstate=states(before,u,v,w);newstate=states(after,u,v,w)
                # Equal probability within a transition; population weights
                # keep different historical snapshot sizes comparable.
                counts+=np.bincount(oldstate*64+newstate,minlength=4096).reshape(64,64)*(total/len(triples))
            audits.append({'population_triples':total,'sampled_triples':len(triples)})
        global_rate=float(dyad_yes.sum()/dyad_count.sum()) if dyad_count.sum() else 0.
        self.fallback=np.divide(dyad_yes+prior_strength*global_rate,dyad_count+prior_strength)
        totals=counts.sum(axis=1);success=counts[:,1::2].sum(axis=1)
        self.probability=(success+prior_strength*self.fallback[np.arange(64)%4])/(totals+prior_strength)
        self.transition_counts=counts
        self.a=graphs[-1]
        reciprocal=self.a.multiply(self.a.T).tocsr()
        one=(self.a-reciprocal).tocsr()
        # Relation x encodes (u->w,w->u); y encodes (v->w,w->v).
        relation={1:one,2:one.T.tocsr(),3:reciprocal}
        self.support={(x,y):(relation[x]@relation[y].T).tocsr() for x in relation for y in relation}
        self.audit={'name':'TKDE_TriadApprox','reproduction':False,'snapshots':6,'H':H,
                    'T':T,'max_triples_per_transition':max_triples,'prior_strength':prior_strength,
                    'transitions':audits,'known_nodes':nknown,'global_next_edge_rate':global_rate}

    def score(self,pairs):
        pairs=np.asarray(pairs,int)
        state=at(self.a,pairs).astype(int)+2*at(self.a,pairs[:,::-1]).astype(int)
        numerator=np.zeros(len(pairs));denominator=np.zeros(len(pairs))
        for (x,y),support in self.support.items():
            count=at(support,pairs)
            numerator+=count*self.probability[state+4*x+16*y]
            denominator+=count
        return np.divide(numerator,denominator,out=self.fallback[state].copy(),where=denominator>0)
