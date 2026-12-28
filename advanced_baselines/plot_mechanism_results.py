"""Publication figures from completed, recorded mechanism experiments only."""
from pathlib import Path
import csv
import json
from collections import defaultdict
from mechanism_suite import ROOT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator,NullFormatter,MaxNLocator

NAMES={'collegemsg':'CollegeMsg','email':'Email','mathoverflow':'MathOverflow'}
COLORS={'collegemsg':'#24618A','email':'#C57936','mathoverflow':'#39816B'}


def main():
    out=ROOT/'mechanism_results';figs=out/'figures';figs.mkdir(exist_ok=True)
    manifest=json.loads((out/'manifest.json').read_text())
    if not manifest['completed']:raise RuntimeError('Final mechanism gate has not passed')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
        'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42})
    records=[json.loads(p.read_text()) for p in (out/'scaling').glob('*.json')]
    fig,axes=plt.subplots(1,3,figsize=(17/2.54,6.7/2.54),layout='constrained')
    for dataset in NAMES:
        selected=[r for r in records if r['dataset']==dataset]
        points=[]
        for fraction in (.1,.25,.5,1.):
            group=[r for r in selected if r['fraction']==fraction]
            points.append((np.mean([r['window_events'] for r in group]),
                np.mean([r['feature_seconds'] for r in group]),np.mean([r['peak_working_set']/2**20 for r in group])))
        points=np.asarray(points)
        axes[0].plot(points[:,0],points[:,1],'o-',color=COLORS[dataset],label=NAMES[dataset],markersize=3)
        axes[1].plot(points[:,0],points[:,2],'o-',color=COLORS[dataset],markersize=3)
        full=[r for r in selected if r['fraction']==1.]
        candidate_times=defaultdict(list)
        for r in full:
            for row in r['candidate_timings']:candidate_times[row['candidates']].append(row['score_seconds'])
        sizes=sorted(candidate_times)
        axes[2].plot(sizes,[np.mean(candidate_times[n]) for n in sizes],'o-',color=COLORS[dataset],markersize=3)
    axes[0].set(title='A  Feature construction',xlabel='Window events',ylabel='Seconds')
    axes[1].set(title='B  Fresh-process peak',xlabel='Window events',ylabel='Peak working set (MiB)')
    axes[2].set(title='C  Candidate feature\nassembly',xlabel='Candidate rows',ylabel='Seconds')
    for ax in axes:
        ax.set_xscale('log');ax.grid(alpha=.25);ax.spines[['top','right']].set_visible(False)
        ax.xaxis.set_major_locator(LogLocator(base=10,numticks=4));ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_yscale('log');axes[2].set_yscale('log')
    for ax in [axes[0],axes[2]]:
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=4));ax.yaxis.set_minor_formatter(NullFormatter())
    axes[1].yaxis.set_major_locator(MaxNLocator(4))
    axes[0].legend(fontsize=6.5,frameon=False)
    fig.savefig(figs/'scaling.pdf');fig.savefig(figs/'scaling.png',dpi=240);plt.close(fig)

    paired=json.loads((out/'paired_sensitivity.json').read_text())
    variants=['A8_shuffle','W30H','tau_quarter','tau_four','kappa1','kappa20','train_0.25','train_0.5']
    labels=['Shuffle','W = 30H','Gap = H/4','Gap = 4H','kappa = 1','kappa = 20','Train 25%','Train 50%']
    fig,axes=plt.subplots(1,3,figsize=(17/2.54,8.7/2.54),sharey=True,layout='constrained')
    for ax,dataset in zip(axes,NAMES):
        for i,variant in enumerate(variants):
            row=next(r for r in paired if r['dataset']==dataset and r['variant']==variant and r['model']=='A4' and r['stratum']=='first')
            estimate=row['AP_difference'];lo=row['lower95'];hi=row['upper95']
            ax.plot([lo,hi],[i,i],color=COLORS[dataset],linewidth=1.2)
            ax.scatter([estimate],[i],color=COLORS[dataset],s=16,zorder=3)
        ax.axvline(0,color='#555555',linestyle='--',linewidth=.7)
        ax.set(title=NAMES[dataset],xlabel='First-link AP difference')
        ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(np.arange(len(labels)),labels);axes[0].invert_yaxis()
    fig.savefig(figs/'sensitivity.pdf');fig.savefig(figs/'sensitivity.png',dpi=240);plt.close(fig)
    print(str(figs.resolve()))


if __name__=='__main__':main()
