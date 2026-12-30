"""Regenerate Table 10 and Tables S26-S28 from the supplied study records."""
from collections import Counter
import runpy
import numpy as np
from statistics_vctc import base, src, out, read, write, verify, variance, selection

def support():
    rows = []
    for graph in ('college','email','mathoverflow'):
        counts = read('counts_'+graph+'.csv')
        n = sum(int(r['n']) for r in counts)
        assert all(0 <= int(r['supported']) <= int(r['n']) for r in counts)
        with np.load(src / f'support_{graph}.npz', allow_pickle=False) as z:
            q, mu, v = (z[k].astype(float) for k in ('Q','mu','V'))
            by_window = Counter(zip(z['window'],z['state']))
        expected = Counter({(int(r['window']),int(r['state'])):int(r['supported']) for r in counts})
        assert by_window == expected and (q>0).all() and (mu>=0).all()
        assert (v>=0).all() and (v[mu==0]==0).all()
        pos = mu>0
        with np.load(src / f'moments_{graph}.npz', allow_pickle=False) as z:
            assert np.array_equal(mu[pos],z['mu']) and np.array_equal(v[pos],z['V'])
        ratio = v[pos]/mu[pos]
        p10,p50,p90 = np.quantile(ratio,[.1,.5,.9])
        rows.append(dict(graph=graph,all=n,supported=len(q),zero_mu=sum(~pos),
                         zero_V=sum(v==0),pct_zero_V=100*np.mean(v==0),N=len(ratio),
                         p10=p10,p50=p50,p90=p90,pct_below_half=100*np.mean(ratio<.5),
                         pct_above_two=100*np.mean(ratio>2)))
    write('support.csv',rows)

def metrics():
    windows = read('first_link_windows.csv')
    keys = {(r['scenario'],r['model'],r['seed'],r['T']) for r in windows}
    assert len(keys)==len(windows)==3010
    summaries, details = [], []
    for graph in ('synthetic','college','email','mathoverflow'):
        for r in read(f'metrics_{graph}.csv'):
            if r['state']!='first' or r['model'] not in ('A1','A4'): continue
            if graph=='mathoverflow' and r['negatives']!='100': continue
            tag = dict(panel=r['scenario'],model=r['model'])
            selected = [x for x in windows if (x['scenario'],x['model'])==(r['scenario'],r['model'])]
            assert len(selected)==int(r['test_windows'])
            summary = tag.copy()
            for metric in ('AP','ROC_AUC','Recall20','NDCG20','Brier','ECE10'):
                if metric=='ECE10' and graph=='synthetic':
                    summary[metric]=''
                    continue
                means = []
                for seed in (11,22,33,44,55):
                    v = np.array([float(x[metric]) for x in selected if int(x['seed'])==seed])
                    assert len(v)*5==len(selected) and np.isfinite(v).any()
                    means.append(np.nanmean(v))
                    details.append(dict(**tag,metric=metric,seed=seed,eligible=int(np.isfinite(v).sum()),
                                        scheduled=len(v),mean=means[-1]))
                summary[metric] = np.mean(means)
                np.testing.assert_allclose([summary[metric],np.std(means,ddof=1)],
                                           [float(r[metric+'_mean']),float(r[metric+'_seed_sd'])],
                                           atol=1e-15,rtol=1e-11,err_msg=f'{tag} {metric}')
            summaries.append(summary)
    assert len(summaries)==10
    write('metrics_by_seed.csv',details)
    write('metrics.csv',summaries)

def check_rankings():
    with np.load(out/'rankings.npz',allow_pickle=False) as rankings:
        assert len(rankings.files)==50
        for key in rankings.files:
            fit, draw = key.split('_draw_')
            with np.load(src / f'validation_{draw}.npz',allow_pickle=False) as inputs:
                raw = inputs[fit]
            order = rankings[key]
            assert np.array_equal(np.sort(order),np.arange(len(raw)))
            x = raw[order]
            assert np.all(x[:-1]>=x[1:])
            equal = x[:-1]==x[1:]
            assert np.all(order[:-1][equal]<order[1:][equal])

def main():
    if not __debug__: raise RuntimeError('Run Python without -O to keep all checks enabled.')
    verify()
    support()
    variance()
    selection()
    check_rankings()
    metrics()
    runpy.run_path(str(base/'tables.py'))
    for stem in ('table_10','table_10_variance','table_s26','table_s27','table_s28'):
        p = stem+'.tex'
        if (base/'reference'/p).read_text('utf8') != (out/'tex'/p).read_text('utf8'):
            raise ValueError('Regenerated LaTeX differs from the article in '+p)
    print('PASS: Table 10 (both panels), S26, S27 and S28 match all five LaTeX files.')
    print('Verified 50 rankings, 40 paired choices and 3,010 first-link window records.')

if __name__=='__main__':
    main()
