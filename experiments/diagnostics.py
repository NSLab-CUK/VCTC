from prefix_study import *
from vctc import kernel_matrix, kernel_statistics, conditional_moments
from binned_reference import compute_binned_features
from itertools import combinations
from scipy.stats import rankdata

def verify():
    cases=[]
    for m in range(1,5):
        for n in range(1,5):
            s=np.array([0.,.5,1.9,2.])[:m]
            t=np.array([.5,1.1,2.,3.])[:n]
            K=kernel_matrix(s,t,4.,2.,1.,1.5)
            stats=kernel_statistics(s,t,4.,2.,1.,1.5)
            for a in range(m+1):
                for b in range(n+1):
                    vals=np.array([sum(K[i,j] for i in x for j in y)
                                   for x in combinations(range(m),a) for y in combinations(range(n),b)])
                    mu,var=conditional_moments(stats,a,b)
                    p,q=a/m,b/n
                    p2=a*(a-1)/(m*(m-1)) if m>1 else 0
                    q2=b*(b-1)/(n*(n-1)) if n>1 else 0
                    second=p2*q2*stats.S**2+(p-p2)*q2*stats.R2+p2*(q-q2)*stats.C2+(p-p2)*(q-q2)*stats.F
                    errors=np.abs([vals.mean()-mu,(vals**2).mean()-second,vals.var()-var])
                    assert max(errors)<1e-12
                    cases.append(dict(m=m,n=n,a=a,b=b,arrangements=len(vals),mean_error=errors[0],
                                      second_error=errors[1],variance_error=errors[2]))
    write_rows(HERE/'results'/'enumeration.csv',cases)

def ranks(dataset):
    events,meta=load_dataset(dataset)
    H=meta['H']
    rows=[]
    bin_rows=[]
    for day in SPLITS[dataset][2]:
        b=WindowFeatures(events,day*H,7*H,3.5*H,H,3*H,H=H,baselines=False)
        # Nonzero Q is a sparse enumeration of all supported directed dyads.
        u,v=b.Q.nonzero()
        pairs=np.column_stack((u,v))
        pairs=pairs[(u!=v)&(at(b.history,pairs)==0)]
        d=b.stats(pairs)
        future=events[(events[:,2]>=day*H)&(events[:,2]<(day+1)*H)]
        N=b.n
        positive=np.isin(pairs[:,0]*N+pairs[:,1],future[:,0].astype(int)*N+future[:,1].astype(int))
        selected=pairs[positive]
        if len(selected):
            base={tuple(pair):dict(C=c,Q=q) for pair,c,q in zip(selected,d['C'][positive],d['Q'][positive])}
            for width in (H,3*H):
                terms=compute_binned_features(events,day*H,7*H,3.5*H,H,3*H,width,base_features=base,candidates=base)
                assert set(terms)==set(base)
                vs=np.array([terms[tuple(pair)]['V'] for pair in selected])
                ds=np.array([terms[tuple(pair)]['D'] for pair in selected])
                bin_rows.append(dict(day=day,width_H=width/H,positive_support=len(selected),
                    unstratified_degenerate=int((d['V'][positive]<=1e-12).sum()),
                    stratified_degenerate=int((vs<=1e-12).sum()),
                    absolute_residual_sum=float(np.abs(ds).sum()),
                    unstratified_absolute_residual_sum=float(np.abs(d['D'][positive]).sum())))
        raw=positive&(d['C']>0)
        unshrunk=d['D']/np.sqrt(d['V']+1e-6)
        series=[rankdata(k,method='average') for k in (d['C'],d['D'],unshrunk,d['Z'])]
        rows.append(dict(day=day,supported_first=len(pairs),positive_with_raw=int(raw.sum()),
                         lower_C_to_D=int((raw&(series[1]<series[0])).sum()),
                         lower_D_to_normalized=int((raw&(series[2]<series[1])).sum()),
                         lower_normalized_to_Z=int((raw&(series[3]<series[2])).sum()),
                         lower_C_to_Z=int((raw&(series[3]<series[0])).sum()),
                         higher_C_to_Z=int((raw&(series[3]>series[0])).sum())))
    write_rows(HERE/'results'/dataset/'rank_changes.csv',rows)
    write_rows(HERE/'results'/dataset/'positive_bins.csv',bin_rows)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        verify()
        for network in SPLITS:
            ranks(network)

