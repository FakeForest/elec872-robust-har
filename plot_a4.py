"""Figure 4 for IEEE v3, from the A1/A3 paired score experiment."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
O=Path('report_v3')
O.mkdir(exist_ok=True)
x=pd.read_csv('results/a4/curves.csv')
y=x.groupby(['model','rule','k']).risk.mean().unstack(['model','rule'])*100
cov=y.index.to_numpy()/2947*100
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,
    'xtick.major.size':2,'ytick.major.size':2,'axes.linewidth':.55,'axes.labelpad':2,'legend.frameon':False})
fig,(ax,lower)=plt.subplots(2,1,figsize=(3.33,2.66),sharex=True,
        gridspec_kw={'height_ratios':[1.55,1],'hspace':.23})
for a in (ax,lower):
    a.grid(axis='y',color='#dce3e7',lw=.55)
    a.axvline(90,color='#555555',ls=':',lw=.85)
    a.set_xlim(60,100)
    a.set_axisbelow(True)
for m,c,ls in [('A1','#17496b','-'),('A3','#be4e20','--')]:
    a=y[m,'confidence'];b=y[m,'A4']
    ax.plot(cov,a,c=c,ls=ls,lw=1.3,label=m)
    lower.plot(cov,b-a,c=c,ls=ls,lw=.92)
    lower.scatter([cov[2652]],[b.loc[2653]-a.loc[2653]],s=11,color=c,zorder=4)
ax.legend(loc='upper left',ncol=2,handlelength=1.8,columnspacing=1)
ax.set_ylabel('Error (%)');ax.set_ylim(0,10.3);ax.set_yticks([0,3,6,9])
diff=np.stack([(y[m,'A4']-y[m,'confidence'])[cov>=60] for m in ['A1','A3']])
bound=np.ceil(np.abs(diff).max()*10)/10+.04
lower.set_ylim(-bound,bound)
lower.axhline(0,color='#48535d',lw=.7)
lower.set_ylabel('Change (pp)')
lower.set_xlabel('Coverage (%)')
lower.set_xticks([60,70,80,90,100])
fig.align_ylabels()
fig.savefig(O/'risk.pdf',bbox_inches='tight',pad_inches=.025)
plt.close(fig)

