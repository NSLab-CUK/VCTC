"""Exact time-stratified fixed-count reference without dense event-pair kernels."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt

import numpy as np

from vctc import (_decayed_window_sums, _nonnegative, compute_features,
                  kernel_matrix, kernel_statistics)


def covariance_for_bins(bin_ids, selected):
    """Small-matrix reference helper, also used in exhaustive validation."""
    bin_ids = np.asarray(bin_ids)
    selected = np.asarray(selected, dtype=float)
    mean = np.zeros(len(bin_ids))
    cov = np.zeros((len(bin_ids), len(bin_ids)))
    for group in np.unique(bin_ids):
        idx = np.flatnonzero(bin_ids == group)
        m = len(idx)
        p = selected[idx].sum() / m
        mean[idx] = p
        if m > 1:
            alpha = p * (1-p) * m / (m-1)
            cov[np.ix_(idx, idx)] = alpha*(np.eye(m)-np.ones((m,m))/m)
    return mean, cov


def dense_binned_moments(K, incoming_bins, outgoing_bins, x, y):
    """General covariance formula, for small verification problems only."""
    p, sx = covariance_for_bins(incoming_bins, x)
    q, sy = covariance_for_bins(outgoing_bins, y)
    K = np.asarray(K, float)
    mu = float(p @ K @ q)
    var = float(np.trace(K.T@sx@K@sy)+q@K.T@sx@K@q+p@K@sy@K.T@p)
    return mu, max(0., var)


def binned_summaries(s, t, T, tau_r, tau_g, delta, bin_width, origin=0.):
    """Scan summaries for row-bin, column-bin, and interaction variance.

    Costs O((B_in+B_out)(m+n) + m B_out^2 + n B_in^2), without m*n storage.
    Bin-specific Gram matrices preserve cross-bin linear-term covariances.
    """
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('bin_width must be finite and positive')
    s, t = np.asarray(s, float), np.asarray(t, float)
    if np.any(s[1:] < s[:-1]) or np.any(t[1:] < t[:-1]):
        raise ValueError('binned_summaries requires sorted time arrays')
    in_ids = np.floor((s-origin)/bin_width).astype(np.int64)
    out_ids = np.floor((t-origin)/bin_width).astype(np.int64)
    _, ig = np.unique(in_ids, return_inverse=True)
    _, jh = np.unique(out_ids, return_inverse=True)
    mg = np.bincount(ig)
    nh = np.bincount(jh)
    G, B = len(mg), len(nh)
    rows = np.zeros((len(s), B))
    cols = np.zeros((len(t), G))
    recency = np.exp(-(T-t)/tau_r)
    for h in range(B):
        mask = jh == h
        rows[:, h] = _decayed_window_sums(-t[mask][::-1], recency[mask][::-1],
                                           -s[::-1], 1/tau_g, delta)[::-1]
    for g in range(G):
        cols[:, g] = recency*_decayed_window_sums(s[ig==g], np.ones(mg[g]),
                                                  t, 1/tau_g, delta)
    S = np.array([rows[ig==g].sum(axis=0) for g in range(G)])
    row_grams = np.array([rows[ig==g].T@rows[ig==g]-np.outer(S[g], S[g])/mg[g]
                          for g in range(G)])
    col_grams = np.array([cols[jh==h].T@cols[jh==h]-np.outer(S[:,h],S[:,h])/nh[h]
                          for h in range(B)])
    J = np.zeros((G,B))
    for g in range(G):
        square_cols = recency**2*_decayed_window_sums(s[ig==g], np.ones(mg[g]),
                                                      t, 2/tau_g, delta)
        for h in range(B):
            F = float(square_cols[jh==h].sum())
            R2 = float(rows[ig==g,h] @ rows[ig==g,h])
            C2 = float(cols[jh==h,g] @ cols[jh==h,g])
            scale = F+R2/nh[h]+C2/mg[g]+S[g,h]**2/(mg[g]*nh[h])
            J[g,h] = _nonnegative(F-R2/nh[h]-C2/mg[g]+S[g,h]**2/(mg[g]*nh[h]),
                                   scale, 'binned interaction norm')
    return dict(ig=ig,jh=jh,mg=mg,nh=nh,S=S,row_grams=row_grams,col_grams=col_grams,J=J)


def moments_from_summaries(summary, incoming_counts, outgoing_counts):
    mg, nh = summary['mg'], summary['nh']
    p = np.asarray(incoming_counts, float)/mg
    q = np.asarray(outgoing_counts, float)/nh
    alpha = np.divide(p*(1-p)*mg, mg-1, out=np.zeros(len(mg)), where=mg>1)
    beta = np.divide(q*(1-q)*nh, nh-1, out=np.zeros(len(nh)), where=nh>1)
    row_values = np.einsum('h,ghk,k->g', q,summary['row_grams'],q)
    col_values = np.einsum('g,hgk,k->h', p,summary['col_grams'],p)
    row_scale = np.einsum('h,ghk,k->g',q,np.abs(summary['row_grams']),q)
    col_scale = np.einsum('g,hgk,k->h',p,np.abs(summary['col_grams']),p)
    # Gram matrices may have cancellation of exactly constant row/column sums.
    # Its arithmetic scale is bounded by the uncentered total block sums.
    for g in range(len(mg)):
        scale = max(row_scale[g],float((summary['S'][g]@q)**2/mg[g]))
        row_values[g] = _nonnegative(float(row_values[g]),scale,'binned row norm')
    for h in range(len(nh)):
        scale = max(col_scale[h],float((p@summary['S'][:,h])**2/nh[h]))
        col_values[h] = _nonnegative(float(col_values[h]),scale,'binned column norm')
    var = float(alpha@row_values+beta@col_values+alpha@summary['J']@beta)
    return float(p@summary['S']@q), var


def compute_binned_features(events,T,W,tau_r,tau_g,delta,bin_width,
                            kappa=5.,eps=1e-6,origin=0.,base_features=None,candidates=None):
    """Candidate features for actual fixed counts within pre-defined time bins."""
    events = np.asarray(events,float)
    if events.size == 0:
        return {}
    history=events[(events[:,2]>=T-W)&(events[:,2]<T)&(events[:,0]!=events[:,1])]
    history=history[np.argsort(history[:,2],kind='stable')]
    if base_features is None:
        base_features=compute_features(history,T,W,tau_r,tau_g,delta,kappa,eps)
    incoming,outgoing=defaultdict(list),defaultdict(list)
    for e in history:
        incoming[int(e[1])].append(e); outgoing[int(e[0])].append(e)
    result={}
    target_lookup=None
    if candidates is not None:
        target_lookup=defaultdict(set)
        for u,v in candidates: target_lookup[int(u)].add(int(v))
    for w in sorted(incoming.keys() & outgoing.keys()):
        inc,out=np.asarray(incoming[w]),np.asarray(outgoing[w])
        sources,targets=np.unique(inc[:,0]).astype(int),np.unique(out[:,1]).astype(int)
        if target_lookup is None:
            pairs=[(u,v) for u in sources for v in targets if u!=v]
        else:
            target_set=set(map(int,targets))
            pairs=[(int(u),v) for u in sources if int(u) in target_lookup
                    for v in target_lookup[int(u)] & target_set if int(u)!=v]
        if not pairs:
            continue
        summ=binned_summaries(inc[:,2],out[:,2],T,tau_r,tau_g,delta,bin_width,origin)
        ac={u:np.bincount(summ['ig'][inc[:,0]==u],minlength=len(summ['mg'])) for u in sources}
        bc={v:np.bincount(summ['jh'][out[:,1]==v],minlength=len(summ['nh'])) for v in targets}
        for u,v in pairs:
            mu,var=moments_from_summaries(summ,ac[u],bc[v])
            r=result.setdefault((int(u),int(v)),dict(mu=0.,V=0.))
            r['mu']+=mu; r['V']+=var
    for pair,r in result.items():
        original=base_features[pair]
        r['C'],r['Q']=original['C'],original['Q']
        r['D']=r['C']-r['mu']
        if r['V']==0 and abs(r['D'])<=1e-12*max(1.,r['C'],r['mu']): r['D']=0.
        r['Z']=r['Q']/(r['Q']+kappa)*r['D']/sqrt(r['V']+eps)
    return result
