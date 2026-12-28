"""Author-informed 41-feature Sequential Stacking adapter.

Source: hexie1995/Sequential-Link-Prediction, MIT,
commit ef085886e247b001ec4a49ef0f3c829999dc3e0e, TOLP.py,
gen_topol_feats_timed (41 columns, explicitly excludes personalized PageRank).
All 41 definitions are retained. Isolates are removed only from expensive
calculations whose exact known-node normalization can be restored algebraically.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import time
import warnings

from mechanism_suite import ROOT
import numpy as np
import networkx as nx
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

FEATURES=['com_ne','ave_deg_net','var_deg_net','ave_clust_net','num_triangles_1','num_triangles_2',
 'pag_rank1','pag_rank2','clust_coeff1','clust_coeff2','ave_neigh_deg1','ave_neigh_deg2',
 'eig_cent1','eig_cent2','deg_cent1','deg_cent2','clos_cent1','clos_cent2','betw_cent1','betw_cent2',
 'load_cent1','load_cent2','ktz_cent1','ktz_cent2','pref_attach','LHN','svd_edges','svd_edges_dot',
 'svd_edges_mean','svd_edges_approx','svd_edges_dot_approx','svd_edges_mean_approx','short_path',
 'deg_assort','transit_net','diam_net','num_nodes','num_edges','jacc_coeff','res_alloc_ind','adam_adar']
assert len(FEATURES)==41


def eigenvector_power(A,n):
    if n==0:return np.zeros(0)
    tolerance=1e-6
    while tolerance<=1:
        x=np.ones(n)/n
        for _ in range(100):
            previous=x.copy();x=previous+A@previous
            x/=np.linalg.norm(x) or 1.
            if np.abs(x-previous).sum()<n*tolerance:return x
        tolerance*=10
    raise RuntimeError('Eigenvector centrality did not converge under author tolerance ladder')


class Topology41:
    def __init__(self,edges,known_nodes):
        started=time.perf_counter()
        self.nodes=np.asarray(known_nodes,int);self.n=len(self.nodes)
        self.mapping={int(u):i for i,u in enumerate(self.nodes)}
        mapped={(min(self.mapping[int(u)],self.mapping[int(v)]),max(self.mapping[int(u)],self.mapping[int(v)]))
                for u,v in np.asarray(edges).reshape(-1,2) if int(u)!=int(v)}
        self.G=nx.Graph();self.G.add_edges_from(sorted(mapped))
        self.active=np.array(sorted(self.G),int);na=len(self.active)
        self.local={int(u):i for i,u in enumerate(self.active)}
        self.A=nx.to_scipy_sparse_array(self.G,nodelist=self.active,dtype=float,format='csr') if na else sp.csr_matrix((0,0))
        rows=[];cols=[]
        for u,v in mapped:rows.extend((u,v));cols.extend((v,u))
        self.full=sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(self.n,self.n))
        self.degree=np.asarray(self.full.sum(axis=1)).ravel()
        self.cn=(self.full@self.full).tocsr()
        full_graph=nx.Graph();full_graph.add_nodes_from(range(self.n));full_graph.add_edges_from(mapped)
        self.stats={}
        def vec(name,values,factor=1.,default=0.):
            a=np.full(self.n,default,float)
            for u,value in values.items():a[u]=factor*value
            self.stats[name]=a
        vec('tri',nx.triangles(self.G));vec('cluster',nx.clustering(self.G))
        vec('neighbor',nx.average_neighbor_degree(self.G))
        vec('pagerank',nx.pagerank(full_graph))
        self.stats['eigen']=eigenvector_power(self.full,self.n)
        self.stats['degree']=self.degree/max(1,self.n-1)
        vec('close',nx.closeness_centrality(self.G),factor=(na-1)/max(1,self.n-1) if na else 0.)
        scale=max(1,(self.n-1)*(self.n-2))
        vec('between',nx.betweenness_centrality(self.G,normalized=False),factor=2/scale)
        vec('load',nx.load_centrality(self.G,normalized=False),factor=1/scale)
        # Author Katz uses alpha=0.1, beta=1 and normalized signed solution.
        katz=np.ones(self.n)
        if na:katz[self.active]=spsolve(sp.eye(na,format='csr')-.1*self.A,np.ones(na))
        norm=np.sign(katz.sum())*np.linalg.norm(katz)
        self.stats['katz']=katz/norm if norm else katz
        self.shortest=dict(nx.all_pairs_shortest_path_length(self.G))
        mean=float(self.degree.mean()) if self.n else 0.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            assort=float(nx.degree_assortativity_coefficient(self.G)) if mapped else np.nan
        self.global_stats={'ave_deg_net':mean,
            'var_deg_net':float(np.sqrt(np.sum((self.degree-mean)**2)/max(1,self.n-1))),
            'ave_clust_net':float(self.stats['cluster'].mean()) if self.n else 0.,
            'deg_assort':assort,'transit_net':nx.transitivity(self.G),
            'diam_net':nx.diameter(self.G) if na==self.n and na and nx.is_connected(self.G) else np.inf,
            'num_nodes':self.n,'num_edges':len(mapped)}
        if na:
            # Undirected A is symmetric: singular values are absolute eigenvalues.
            eig,V=np.linalg.eigh(self.A.toarray())
            padded=np.sort(np.concatenate((np.abs(eig),np.zeros(self.n-na))))[::-1]
            threshold=padded[min(int(np.ceil(np.sqrt(self.n))),self.n-1)]
            tol=32*np.finfo(float).eps*max(1.,float(np.abs(eig).max()))
            kept=np.abs(eig)>=max(0.,threshold-tol)
            self.low=(V[:,kept]*eig[kept])@V[:,kept].T
            self.lowdot=self.low@self.low
            self.lowmean=self.low@self.A
            self.rank_kept=int(np.count_nonzero(kept));self.threshold=float(threshold)
        else:
            self.low=self.lowdot=self.lowmean=np.zeros((0,0));self.rank_kept=0;self.threshold=0.
        self.seconds=time.perf_counter()-started

    def _index_features(self):
        if hasattr(self,'active_index'):return
        self.global_index=np.full(int(self.nodes.max())+1,-1,int) if self.n else np.zeros(0,int)
        self.global_index[self.nodes]=np.arange(self.n)
        self.active_index=np.full(self.n,-1,int);self.active_index[self.active]=np.arange(len(self.active))
        inv=np.divide(1.,self.degree,out=np.zeros(self.n),where=self.degree>0)
        invlog=np.divide(1.,np.log(np.maximum(self.degree,2)),out=np.zeros(self.n),where=self.degree>1)
        self.ra=(self.full@sp.diags(inv)@self.full).tocsr()
        self.aa=(self.full@sp.diags(invlog)@self.full).tocsr()
        self.distances=np.full((len(self.active),len(self.active)),np.inf)
        for u,targets in self.shortest.items():
            ix=self.local[u]
            for v,distance in targets.items():self.distances[ix,self.local[v]]=distance

    def matrix(self,pairs):
        self._index_features()
        pairs=np.asarray(pairs,int)
        u=self.global_index[pairs[:,0]];v=self.global_index[pairs[:,1]]
        values={key:np.full(len(pairs),value) for key,value in self.global_stats.items()}
        for prefix,key in [('num_triangles_','tri'),('pag_rank','pagerank'),('clust_coeff','cluster'),
            ('ave_neigh_deg','neighbor'),('eig_cent','eigen'),('deg_cent','degree'),('clos_cent','close'),
            ('betw_cent','between'),('load_cent','load'),('ktz_cent','katz')]:
            values[prefix+'1']=self.stats[key][u];values[prefix+'2']=self.stats[key][v]
        common=np.asarray(self.cn[u,v]).ravel()
        product=self.degree[u]*self.degree[v]
        values.update(com_ne=common,pref_attach=product,
            LHN=np.divide(common,product,out=np.zeros(len(pairs)),where=product>0),
            svd_edges=np.asarray(self.full[u,v]).ravel(),svd_edges_dot=common,
            svd_edges_mean=np.divide(common,self.degree[v],out=np.zeros(len(pairs)),where=self.degree[v]>0))
        low=np.zeros(len(pairs));lowdot=low.copy();lowmean=low.copy();short=np.full(len(pairs),np.inf)
        ia,ib=self.active_index[u],self.active_index[v]
        valid=(ia>=0)&(ib>=0)
        low[valid]=self.low[ia[valid],ib[valid]]
        lowdot[valid]=self.lowdot[ia[valid],ib[valid]]
        lowmean[valid]=self.lowmean[ia[valid],ib[valid]]/self.degree[v[valid]]
        short[valid]=self.distances[ia[valid],ib[valid]]
        ra=np.asarray(self.ra[u,v]).ravel();aa=np.asarray(self.aa[u,v]).ravel()
        union=self.degree[u]+self.degree[v]-common
        values.update(svd_edges_approx=low,svd_edges_dot_approx=lowdot,svd_edges_mean_approx=lowmean,
            short_path=short,jacc_coeff=np.divide(common,union,out=np.zeros(len(pairs)),where=union>0),
            res_alloc_ind=ra,adam_adar=aa)
        return np.column_stack([values[name] for name in FEATURES])


def temporal_features(events,T,H,pairs,q=3):
    known=np.unique(events[events[:,2]<T,:2]).astype(int)
    matrices=[];audits=[]
    for lag in range(q,0,-1):
        window=events[(events[:,2]>=T-lag*H)&(events[:,2]<T-(lag-1)*H)]
        model=Topology41(window[:,:2],known)
        matrices.append(model.matrix(pairs));audits.append(dict(lag=lag,active_nodes=len(model.active),
            known_nodes=model.n,feature_seconds=model.seconds,rank_kept=model.rank_kept,threshold=model.threshold))
    # Author RF pipeline replaces non-finite values with zero; no test fitting.
    return np.nan_to_num(np.column_stack(matrices),nan=0.,posinf=0.,neginf=0.).astype(np.float32),audits


def author_small_reference(A,pairs):
    """Load only the original helper/function AST; avoid unrelated old imports."""
    import pandas as pd
    from scipy import linalg
    path=ROOT/'external'/'Sequential-Link-Prediction'/'TOLP.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    names={'adj_to_nodes_edges','gen_topol_feats_timed'}
    selected=ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names],type_ignores=[])
    namespace=dict(np=np,nx=nx,pd=pd,time=time,linalg=linalg)
    exec(compile(selected,str(path),'exec'),namespace)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        frame,_=namespace['gen_topol_feats_timed'](A,pairs)
    return frame[FEATURES].to_numpy(float)
