"""History-frozen Base3 and a stated continuous-time BP/PMI adaptation.

Base3 follows the author's initialization and default parameters at each T:
the last 10% timestamp quantile for EdgeBank, top 1000 destinations, one
PopTrack batch over the available history, and the last 100 outgoing events
with a 1,000,000-second tCoMem horizon. No state is updated in [T,T+H).
This is a fixed-horizon adaptation, not the author's event-online benchmark.

BP uses unweighted strict time-respecting paths with lag <= delta. For each
mediator w, P_w(u,v) is the path count divided by all paths through w. Scores
are sum_w P_w(u,v) and sum_w P_w(u,v) log2(P_w(u,v)/(p_w(u)q_w(v))), where
p and q are marginals of P_w. This extends the discrete-step BP statistic to
a lag interval and makes a pair-level ranking; it is NOT the original
node-level mutual-information statistic or the VCTC fixed-count reference.
"""
from __future__ import annotations
from collections import defaultdict, deque
import time
import numpy as np
from scipy import sparse as sp
from scalable_features import at, coo


class FrozenBase3:
    def __init__(self, events, T, n_nodes, top_k=1000, memory_span=.1,
                 co_weight=1., time_window=1_000_000/86400.):
        h=events[events[:,2]<T]
        self.n=n_nodes
        self.popularity=np.bincount(h[:,1].astype(int),minlength=n_nodes).astype(np.float32)
        self.popularity*=np.float32(.95)
        self.top=np.zeros(n_nodes,bool)
        # Eligibility and tie ordering must not depend on future-only nodes or
        # on the arbitrary amount of zero padding in the global node schema.
        known=np.unique(h[:,:2]).astype(int)
        order=np.lexsort((-known,-self.popularity[known]))
        self.top[known[order[:top_k]]]=True
        self.top_k_policy='history-known nodes; descending popularity then descending node ID; version2'
        if len(h):
            recent=h[h[:,2]>=np.quantile(h[:,2],1-memory_span)]
            self.edge=coo(np.ones(len(recent)),recent[:,0].astype(int),recent[:,1].astype(int),n_nodes)
        else:self.edge=sp.csr_matrix((n_nodes,n_nodes))
        u,v=h[:,0].astype(int),h[:,1].astype(int)
        hist=coo(np.ones(len(h)),u,v,n_nodes)
        self.co=(hist+hist.T).tocsr()
        last=defaultdict(lambda:deque(maxlen=100))
        for u,v,t in h:last[int(u)].append((int(v),float(t)))
        self.source=np.zeros(n_nodes)
        for u,entries in last.items():
            self.source[u]=sum(np.exp(-(T-t)/time_window)*float(self.popularity[v])
                               for v,t in entries if 0<=T-t<=time_window)
        self.co_weight=co_weight

    def score(self,pairs,method='multi_conf'):
        u,v=np.asarray(pairs,int).T
        eb=(at(self.edge,pairs)>0).astype(float);pt=self.top[v].astype(float)
        count=at(self.co,pairs)
        raw=self.source[u]+self.co_weight*count/(1+count)
        cm=raw/(1+raw)
        if method=='uniform':return .33*(eb+pt+cm)
        if method=='EB_conf':
            return (.2+.3*eb)*eb+(.3-.1*eb)*pt+(.5-.2*eb)*cm
        if method!='multi_conf':raise ValueError(method)
        a=np.where(eb>0,np.where(pt>0,.35,.45),np.where(pt>0,.15,.20))
        b=np.where(eb>0,np.where(pt>0,.45,.25),np.where(pt>0,.70,.45))
        return a*eb+b*pt+(1-a-b)*cm


def bp_matrices(events,T,W,delta,n):
    h=events[(events[:,2]<T)&(events[:,2]>=T-W)]
    inc=defaultdict(list);out=defaultdict(list)
    for u,v,t in h:
        inc[int(v)].append((int(u),t));out[int(u)].append((int(v),t))
    probability=sp.csr_matrix((n,n));information=sp.csr_matrix((n,n))
    for w in inc.keys()&out.keys():
        ie=np.asarray(inc[w]);oe=np.asarray(out[w]);counts=defaultdict(int)
        for v,t in oe:
            left=np.searchsorted(ie[:,1],t-delta,side='left')
            right=np.searchsorted(ie[:,1],t,side='left')
            sources,ct=np.unique(ie[left:right,0].astype(int),return_counts=True)
            for u,k in zip(sources,ct):counts[(int(u),int(v))]+=int(k)
        if not counts:continue
        pairs=np.asarray(list(counts),int);p=np.asarray(list(counts.values()),float)
        p/=p.sum()
        px=np.bincount(pairs[:,0],weights=p,minlength=n)
        py=np.bincount(pairs[:,1],weights=p,minlength=n)
        info=p*np.log2(p/(px[pairs[:,0]]*py[pairs[:,1]]))
        probability+=coo(p,pairs[:,0],pairs[:,1],n)
        information+=coo(info,pairs[:,0],pairs[:,1],n)
    return probability,information


def prepare_window(events,T,H,features):
    tick=time.perf_counter()
    from triad_approximation import TriadApproximation
    base=FrozenBase3(events,T,features.n)
    bp,pmi=bp_matrices(events,T,features.W,features.delta,features.n)
    triad=TriadApproximation(events,T,H,features.n)
    return dict(base3=base,bp=bp,pmi=pmi,triad=triad,base3_policy_version=2,seconds=time.perf_counter()-tick)


def score_pairs(context,pairs):
    return {'Base3Frozen':context['base3'].score(pairs),
            'BPProbability':at(context['bp'],pairs),
            'BPPMI':at(context['pmi'],pairs),
            'TKDE_TriadApprox':context['triad'].score(pairs)}
