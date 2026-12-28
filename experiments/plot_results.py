"""Render the empirical coverage and sampling-error figure from window-level records."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/'results'/'.mpl-cache'))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def draw():
    result=ROOT/'results'
    email=pd.read_csv(result/'email/coverage.csv').query('state == 0')
    audit=pd.read_csv(result/'mathoverflow/sampling.csv')
    fig, axes=plt.subplots(1,2,figsize=(8.0,3.05),gridspec_kw={'width_ratios':[1.22,1]})
    plt.rcParams.update({'pdf.fonttype':42})
    a,b=axes
    un=email.positive-email.pos_support
    a.bar(email.day,email.pos_support,color='#176b71',width=.8,label='Forward support')
    a.bar(email.day,un,bottom=email.pos_support,color='#ced8de',width=.8,label='No forward support')
    a.set(xticks=[63,67,71,75,79,83],xlabel='Day since first email',ylabel='First-link positives',ylim=(0,173))
    a.legend(loc='upper right',frameon=False,fontsize=8)
    a.set_title('(a)  Email prefix',loc='left',fontsize=11,fontweight='bold')
    for j,(week,g) in enumerate(audit.groupby('day')):
        for x,cap in enumerate([20,100,500]):
            data=g[g.cap==cap].sort_values('seed')
            offsets=np.linspace(-.045,.045,len(data))+.16*(j-1)
            b.scatter(x+offsets,(data.sample_A4-data.full_A4)*1000,s=20,
                      color=['#176b71','#995116','#4b4b8d'][j],marker=['o','^','s'][j],
                      alpha=.82,label=f'Week {week}' if x==0 else None,zorder=3)
    b.axhline(0,color='#323c43',lw=.8)
    b.set(xticks=[0,1,2],xticklabels=['20','100','500'],xlabel='Negative cap per source',
          ylabel=r'Sampled minus full AP ($\times 1000$)',xlim=(-.37,2.37),ylim=(-3,37))
    b.set_title('(b)  MathOverflow prefix',loc='left',fontsize=11,fontweight='bold')
    b.legend(loc='upper right',fontsize=8,frameon=False,handletextpad=.3)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.grid(axis='y',color='#e5e9eb',linewidth=.6)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=.5,w_pad=1.5)
    out=ROOT.parent/'manuscript/figures/prefix_diagnostics.pdf'
    fig.savefig(out,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
if __name__=='__main__':
    draw()
