"""Generate print-size vector figures from held-out predictions."""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D=Path('results/stage4')
O=Path('report')
O.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.55,'pdf.fonttype':42,'xtick.major.size':2,'ytick.major.size':2,
                     'axes.labelpad':3,'legend.frameon':False,'font.family':'DejaVu Sans'})
blue='#17496b';orange='#be4e20';teal='#007d71'; gray='#5e6570';plum='#744782'
def save(fig,name):
    fig.savefig(O/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.55,color='#d5d9dc')
    ax.spines[['left','bottom']].set_color('#747c80')
def title(ax,s):
    ax.set_title(s,loc='left',fontsize=8.5,weight='bold',pad=6)
t=pd.read_csv(D/'conditions.csv').pivot(index='condition',columns='model',values='f1')*100
fig,axes=plt.subplots(1,3,figsize=(6.96,2.2),sharey=True,gridspec_kw={'wspace':.13,'width_ratios':[1,1,1.22]})
for ax,heading,cols,x,labels in zip(axes,['(a) Gaussian noise','(b) Lost timestamps','(c) Channel loss'],
    [['clean']+['gaussian_'+s for s in ['0.1','0.3','0.5']],['clean','missing_10','missing_20','missing_40'],
    [a+b for a in ['drop_total_acc_','drop_body_gyro_'] for b in 'xyz']+['drop_accelerometer','drop_gyroscope']],
    [[0,.1,.3,.5],[0,10,20,40],range(8)],
    [['0','.1','.3','.5'],['0','10','20','40'],['Ax','Ay','Az','Gx','Gy','Gz','A','G']]):
    style(ax);title(ax,heading)
    for m,label,c,marker,ls in [('random_forest','RF',gray,'x',':'),('minirocket','MiniRocket',plum,'s','--'),
            ('cnn_lstm','CNN-LSTM',teal,'^','-.'),('cnn_1d','CNN (A0)',orange,'o','-'),('A3','Full (A3)',blue,'D','-')]:
        ax.plot(x,t.loc[cols,m],color=c,label=label,marker=marker,markersize=3.6,lw=1.35,
                linestyle=ls if ax!=axes[2] else 'none',mfc=c if m=='A3' else 'white',mew=1)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,101);ax.set_yticks(range(0,101,20))
axes[2].axvline(5.5,color='#999999',lw=.65)
axes[0].set_ylabel('Macro-F1 (%)')
for ax,label in zip(axes,['Noise SD / channel SD','Missing (%)','Removed axis or sensor']):
    ax.set_xlabel(label)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,-.045),ncol=5,columnspacing=1.25)
save(fig,'stress')
raw=pd.read_csv(D/'metrics.csv')
C=np.load(D/'confusion.npz')['matrix']
fig,axes=plt.subplots(1,3,figsize=(6.95,2.20),gridspec_kw={'wspace':.16})
cmap=LinearSegmentedColormap.from_list('ink',['#f1f5f6','#89bec2','#124767'])
for ax,n,heading in zip(axes,['clean','drop_accelerometer','drop_gyroscope'],['(a) Intact','(b) Accelerometer off','(c) Gyroscope off']):
    cm=C[(raw.model=='A3')&(raw.condition==n)].sum((0,1))
    mat=cm/cm.sum(axis=1,keepdims=True)*100
    ax.imshow(mat,vmin=0,vmax=100,cmap=cmap)
    for i,j in np.ndindex(6,6):
        if mat[i,j]>=.5:
            ax.text(j,i,f'{mat[i,j]:.0f}',ha='center',va='center',fontsize=7.4,
                    color='white' if mat[i,j]>65 else '#112735')
    ax.set_xticks(range(6),['W','U','D','Si','St','L'])
    ax.set_yticks(range(6),['Walk','Up','Down','Sit','Stand','Lie'] if ax==axes[0] else ['']*6)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=2)
    title(ax,heading)
save(fig,'errors')
fig,ax=plt.subplots(figsize=(3.25,1.88))
df=pd.read_csv(D/'curves.csv')
for (key,g),label,c,ls in zip(df.groupby('rule'),['Confidence','With penalty'],[blue,orange],['-','--']):
    y=g.groupby('k').risk.mean()*100
    ax.plot(y.index/2947*100,y,color=c,lw=1.45,label=label,ls=ls)
ax.axvline(90,color=gray,ls=':',lw=.85)
ax.set_xlim(50,100);ax.set_ylim(0,10.3)
ax.set_xlabel('Coverage (%)');ax.set_ylabel('Accepted error (%)')
ax.legend(loc='upper left',fontsize=7.5);style(ax)
save(fig,'risk')
fig,ax=plt.subplots(figsize=(3.22,1.85))
df=pd.read_csv(D/'subjects.csv').pivot(index='subject',columns='model',values='robust')*100
df=df.sort_values('cnn_1d')
y=np.arange(9)
ax.hlines(y,df.cnn_1d,df.A3,color='#98a8b2',lw=1.6)
for k,c,m,label in [('cnn_1d',orange,'o','A0'),('A3',blue,'D','A3')]:
    ax.scatter(df[k],y,s=14,marker=m,color=c,label=label,zorder=3)
ax.set_yticks(y,df.index);ax.set_xlabel('Mean fault macro-F1 (%)');ax.set_ylabel('Test subject')
ax.set_xlim(60,100);ax.legend(loc='upper left',ncol=2,fontsize=7.5,columnspacing=.4,handletextpad=.15,borderpad=.1)
ax.set_axisbelow(True);ax.grid(axis='x',color='#dadde0',lw=.5)
save(fig,'people')


