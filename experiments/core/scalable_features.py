"""Sparse, exact VCTC aggregates and blockwise directed graph baselines."""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from vctc import kernel_statistics, _nonnegative

FEATURE_NAMES=['CN','RA','logQ','reverse_CN','reverse_RA','reverse_logQ',
 'log_out_u','log_in_u','log_out_v','log_in_v','reverse_seen',
 'log_history_count','memory','recency','C','mu','V','Q','D','unshrunk','Z','poisson_Z',
 'reverse_C','reverse_mu','reverse_V','reverse_Q','reverse_D','reverse_unshrunk','reverse_Z','reverse_poisson_Z']

def at(matrix,pairs):
    if not len(pairs):return np.zeros(0)
    return np.asarray(matrix[pairs[:,0],pairs[:,1]]).ravel()

def coo(values,rows,cols,n):
    return sp.coo_matrix((values,(rows,cols)),shape=(n,n)).tocsr()

class WindowFeatures:
    """All features are history-only. Dense candidate matrices are produced in blocks.

    V is computed by three exact sparse matrix products equivalent to the local
    centered formula. Temporal C enumerates legal event pairs, never all n^2
    node pairs. Each mediator's temporary event-pair list is discarded promptly.
    """
    def __init__(self,events,T,W,tau_r,tau_g,delta,H=1,n_nodes=None,baselines=True):
        tick=time.perf_counter()
        self.T,self.W,self.H,self.tau_r,self.tau_g,self.delta=T,W,H,tau_r,tau_g,delta
        self.n=int(events[:,:2].max())+1 if n_nodes is None else n_nodes
        n=self.n
        h=events[events[:,2]<T]
        local=h[h[:,2]>=T-W]
        hu,hv=h[:,0].astype(int),h[:,1].astype(int)
        u,v=local[:,0].astype(int),local[:,1].astype(int)
        self.history=coo(np.ones(len(h)),hu,hv,n)
        self.N=coo(np.ones(len(local)),u,v,n)
        self.memory=coo(np.exp(-(T-h[:,2])/H),hu,hv,n)
        if len(h):
            keys=hu.astype(np.int64)*n+hv
            order=np.argsort(keys,kind='stable');sortedkeys=keys[order]
            starts=np.r_[0,1+np.flatnonzero(np.diff(sortedkeys))]
            latest=np.maximum.reduceat(h[order,2],starts)
            unique=sortedkeys[starts]
            self.recency=coo(np.exp(-(T-latest)/H),unique//n,unique%n,n)
        else:self.recency=sp.csr_matrix((n,n))
        self.in_count=np.asarray(self.N.sum(axis=0)).ravel()
        self.out_count=np.asarray(self.N.sum(axis=1)).ravel()
        self.B=self.N.copy();self.B.data[:]=1
        din=np.asarray(self.B.sum(axis=0)).ravel();dout=np.asarray(self.B.sum(axis=1)).ravel()
        degree=din+dout
        inv=np.divide(1.,degree,out=np.zeros(n),where=degree>0)
        self.din,self.dout=din,dout
        self.CN=(self.B@self.B).tocsr()
        self.RA=(self.B@sp.diags(inv)@self.B).tocsr()
        self.Q=(self.N@self.N).tocsr()
        S=np.zeros(n);jr=np.zeros(n);jc=np.zeros(n);jk=np.zeros(n)
        incoming_order=np.argsort(v,kind='stable');outgoing_order=np.argsort(u,kind='stable')
        incoming=local[incoming_order];outgoing=local[outgoing_order]
        ia=np.r_[0,np.cumsum(np.bincount(v,minlength=n))]
        oa=np.r_[0,np.cumsum(np.bincount(u,minlength=n))]
        C=sp.csr_matrix((n,n))
        # Flush after each mediator: temporary storage depends on one event list.
        event_pair_count=0
        for w in np.flatnonzero((self.in_count>0)&(self.out_count>0)):
            ie=incoming[ia[w]:ia[w+1]];oe=outgoing[oa[w]:oa[w+1]]
            st=kernel_statistics(ie[:,2],oe[:,2],T,tau_r,tau_g,delta,'scan')
            m,nw=st.m,st.n
            S[w]=st.S
            jr[w]=_nonnegative(st.R2-st.S**2/m,max(st.R2,st.S**2/m),'Jr')
            jc[w]=_nonnegative(st.C2-st.S**2/nw,max(st.C2,st.S**2/nw),'Jc')
            jk[w]=_nonnegative(st.F-st.R2/nw-st.C2/m+st.S**2/(m*nw),
                st.F+st.R2/nw+st.C2/m+st.S**2/(m*nw),'JK')
            rows=[];cols=[];values=[];temporary=0
            for _,target,t in oe:
                left=np.searchsorted(ie[:,2],t-delta,side='left')
                right=np.searchsorted(ie[:,2],t,side='left')
                if left>=right:continue
                sources=ie[left:right,0].astype(int)
                gaps=t-ie[left:right,2]
                rows.append(sources);cols.append(np.full(right-left,int(target)))
                values.append(np.exp(-(T-t)/tau_r-gaps/tau_g))
                temporary+=right-left;event_pair_count+=right-left
                if temporary>=500000:
                    C=C+coo(np.concatenate(values),np.concatenate(rows),np.concatenate(cols),self.n)
                    rows=[];cols=[];values=[];temporary=0
            if values:C=C+coo(np.concatenate(values),np.concatenate(rows),np.concatenate(cols),self.n)
        self.C=C
        nc=self.N.tocoo();row,col,data=nc.row,nc.col,nc.data
        p=data/self.in_count[col];q=data/self.out_count[row]
        alpha=np.zeros(len(data));mask=self.in_count[col]>1
        alpha[mask]=p[mask]*(1-p[mask])*self.in_count[col[mask]]/(self.in_count[col[mask]]-1)
        beta=np.zeros(len(data));mask=self.out_count[row]>1
        beta[mask]=q[mask]*(1-q[mask])*self.out_count[row[mask]]/(self.out_count[row[mask]]-1)
        P=coo(p,row,col,self.n);QQ=coo(q,row,col,self.n)
        A=coo(alpha,row,col,self.n);BB=coo(beta,row,col,self.n)
        self.mu=(P@sp.diags(S)@QQ).tocsr()
        P.data**=2;QQ.data**=2
        self.V=(A@sp.diags(jr)@QQ+P@sp.diags(jc)@BB+A@sp.diags(jk)@BB).tocsr()
        self.V.data=np.maximum(self.V.data,0)
        self.extra={};self._katz={}
        if baselines:
            invlog=np.divide(1.,np.log(np.maximum(degree,2)),out=np.zeros(self.n),where=degree>1)
            self.extra['AA']=(self.B@sp.diags(invlog)@self.B).tocsr()
            self.extra['LocalPath']=(self.CN+.001*(self.CN@self.B)).tocsr()
            decay=coo(np.exp(-(T-local[:,2])/tau_r),u,v,self.n)
            self.extra['TemporalCN']=(decay@decay).tocsr()
            self.extra['TemporalRA']=(decay@sp.diags(inv)@decay).tocsr()
            for name,adj in [('Katz',self.B),('TemporalKatz',decay)]:
                active=np.flatnonzero(np.asarray(adj.sum(axis=0)).ravel()+np.asarray(adj.sum(axis=1)).ravel()>0)
                mapping=np.full(self.n,-1,int);mapping[active]=np.arange(len(active))
                sub=adj[active][:,active]
                maxrow=float(np.max(np.asarray(sub.sum(axis=1)).ravel())) if len(active) else 0
                gamma=.5/maxrow if maxrow else 0
                # rho(gamma*A)<=0.5, guaranteeing a convergent Katz resolvent.
                lu=splu((sp.eye(len(active))-gamma*sub.T).tocsc()) if len(active) else None
                self._katz[name]=(active,mapping,lu,{})
        self.audit={'seconds':time.perf_counter()-tick,'events':len(local),'temporal_event_pairs':event_pair_count,
                    'structural_candidate_nnz':int(self.Q.nnz),'nondegenerate_nnz':int(self.V.nnz)}

    def stats(self,pairs,kappa=5,eps=1e-6):
        d={key:at(getattr(self,key),pairs) for key in ('C','mu','V','Q','CN','RA')}
        d['D']=d['C']-d['mu']
        deg=(d['V']==0)&(np.abs(d['D'])<=1e-12*np.maximum(1,np.maximum(d['C'],d['mu'])))
        d['D'][deg]=0
        d['Z']=d['Q']/(d['Q']+kappa)*d['D']/np.sqrt(d['V']+eps)
        return d

    def matrix(self,pairs,kappa=5,eps=1e-6):
        pairs=np.asarray(pairs,int);u,v=pairs.T
        a=self.stats(pairs,kappa,eps);b=self.stats(pairs[:,::-1],kappa,eps)
        cols=[]
        for d in (a,b):cols.extend([d['CN'],d['RA'],np.log1p(d['Q'])])
        cols.extend([np.log1p(self.out_count[u]),np.log1p(self.in_count[u]),np.log1p(self.out_count[v]),
            np.log1p(self.in_count[v]),(at(self.history,pairs[:,::-1])>0).astype(float),
            np.log1p(at(self.history,pairs)),at(self.memory,pairs),at(self.recency,pairs)])
        for d in (a,b):
            cols.extend([d['C'],d['mu'],d['V'],d['Q'],d['D'],d['D']/np.sqrt(d['V']+eps),d['Z'],
                d['Q']/(d['Q']+kappa)*d['D']/np.sqrt(d['mu']+eps)])
        return np.column_stack(cols).astype(np.float32)

    def _katz_scores(self,pairs,name):
        active,mapping,lu,cache=self._katz[name]
        output=np.zeros(len(pairs))
        if lu is None:return output
        uu,vv=mapping[pairs[:,0]],mapping[pairs[:,1]]
        mask=(uu>=0)&(vv>=0)
        needed=np.unique(uu[mask])
        for start in range(0,len(needed),32):
            batch=needed[start:start+32]
            missing=[int(x) for x in batch if int(x) not in cache]
            if missing:
                rhs=np.zeros((len(active),len(missing)));rhs[missing,np.arange(len(missing))]=1
                solved=lu.solve(rhs)
                for j,x in enumerate(missing):cache[x]=solved[:,j].copy()
            for x in batch:
                ix=np.flatnonzero(mask&(uu==x));output[ix]=cache[int(x)][vv[ix]]-(uu[ix]==vv[ix])
            if len(cache)>64:cache.clear()
        return np.maximum(output,0)

    def scores(self,pairs,include_katz=True):
        u,v=pairs.T
        result={};timings={}
        lookups={'CN':self.CN,'RA':self.RA,'Frequency':self.history,'Recency':self.recency,'Memory':self.memory,**self.extra}
        for name,matrix in lookups.items():
            tick=time.perf_counter();result[name]=at(matrix,pairs);timings[name]=time.perf_counter()-tick
        tick=time.perf_counter();result['PA']=self.dout[u]*self.din[v];timings['PA']=time.perf_counter()-tick
        for name,matrix in [('EdgeBank',self.history),('EdgeBankWindow',self.N)]:
            tick=time.perf_counter();result[name]=(at(matrix,pairs)>0).astype(float);timings[name]=time.perf_counter()-tick
        if include_katz:
            for name in self._katz:
                tick=time.perf_counter();result[name]=self._katz_scores(pairs,name);timings[name]=time.perf_counter()-tick
        self.last_score_times=timings
        return result
