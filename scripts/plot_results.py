from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Run with the directory containing paired_gains.csv as the working directory,
# or supply it as the first command-line argument.
import sys
base = Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
p = pd.read_csv(base/'paired_gains.csv')
out = Path(__file__).resolve().parents[1] / 'results' / 'source_target' / 'figures'
out.mkdir(parents=True, exist_ok=True)
budgets = sorted(p.budget.unique())
plt.rcParams.update({'font.size': 12, 'axes.spines.top':False, 'axes.spines.right':False, 'savefig.dpi':240})
for metric in ('mae','rmse'):
    fig, ax = plt.subplots(figsize=(7.4,4.6),layout='constrained')
    for name, lab, marker, offset in [('target','Target only','o',-.18),('joint','Source + target','s',.18)]:
        stat=p.groupby('budget')[f'{name}_{metric}'].agg(['mean','std']).reindex(budgets)
        ax.errorbar(np.array(budgets)+offset,stat['mean'],yerr=stat['std'],marker=marker,capsize=4,lw=2,label=lab)
    ax.set(xticks=budgets,xlabel='Number of target training engines',ylabel=f'Test {metric.upper()} (cycles)',title=f'Learning curve: {metric.upper()}')
    ax.grid(axis='y',alpha=.22); ax.legend(frameon=False)
    ax.text(.01,.02,'Mean ± SD over 10 repeated samples per budget',transform=ax.transAxes,fontsize=9,color='0.35')
    fig.savefig(out/f'learning_curve_{metric}.png'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,4.9),layout='constrained')
for metric,offset,marker in [('mae',-.15,'o'),('rmse',.15,'s')]:
    color=next(ax._get_lines.get_next_color() for _ in range(1))
    for i,b in enumerate(budgets):
        a=p.loc[p.budget==b,f'{metric}_gain'].to_numpy()
        xx=i+offset+np.linspace(-.08,.08,len(a))
        ax.scatter(xx,a,s=19,alpha=.38,color=color)
        ax.errorbar(i+offset,a.mean(),yerr=a.std(ddof=1),fmt=marker,color=color,capsize=5,markersize=8,lw=2,label=f'{metric.upper()} gain' if i==0 else None)
ax.axhline(0,color='0.35',ls='--',lw=1)
ax.set(xticks=range(len(budgets)),xticklabels=budgets,xlabel='Number of target training engines',ylabel='Target-only error − joint error (cycles)',title='Paired transfer gains')
ax.grid(axis='y',alpha=.2); ax.legend(frameon=False,loc='upper right')
ax.text(.01,.02,'Dots: individual runs; markers and bars: mean ± SD',transform=ax.transAxes,fontsize=9,color='0.35')
fig.savefig(out/'paired_transfer_gains.png'); plt.close(fig)
