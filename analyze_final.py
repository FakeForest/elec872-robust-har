"""Compute all metrics from saved holdout predictions. No model selection or retraining."""
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.special import softmax, logsumexp
from sklearn.metrics import f1_score
D=Path('results/stage4')
cfg=json.loads((D/'design.json').read_text())
frozen=json.loads((D/'frozen.json').read_text())['training']
idx=np.load(D/'index.npz')
y,sub=idx['labels'],idx['subjects']
ids,city=np.unique(sub,return_inverse=True)
assert len(ids)==9 and len(y)==2947 and len(set(idx['windows']))==len(y)
S=cfg['train']
rows=[]; cms=[]; sel=[]; curves=[]; bysub=[]; predictions=[]
def save(df,name):
    df.to_csv(D/(name+'.csv'),index=False,float_format='%.10g')
def cal_stats(z,frac,s,condition,d):
    f=frozen[str(s)]; t=f['temperature']
    def ce(u):
        a=z.astype(float)/u
        return np.mean(logsumexp(a,axis=1)-a[np.arange(len(y)),y-1])
    probs=softmax(z.astype(float)/t,axis=1)
    errors=probs.argmax(1)+1!=y
    conf=probs.max(1)
    k=int(np.ceil(cfg['target']*len(y)))
    for name,thr in f['thresholds'].items():
        q=conf if name=='confidence' else conf-cfg['penalty']*frac
        keep=q>=thr
        rank=np.argsort(-q,kind='stable')
        r=errors[rank].cumsum()/np.arange(1,len(y)+1)
        sel.append(dict(condition=condition,seed=s,draw=d,rule=name,temperature=t,threshold=thr,
                        accepted=keep.sum(),errors=errors[keep].sum(),coverage=keep.mean(),
                        risk=errors[keep].mean() if keep.any() else np.nan,full=errors.mean(),matched=r[k-1],
                        aurc=r.mean(),nll_raw=ce(1),nll_scaled=ce(t)))
        if condition=='mixture':
            curves.append(pd.DataFrame(dict(seed=s,draw=d,rule=name,k=np.arange(1,len(y)+1),risk=r)))
            predictions.append(pd.DataFrame(dict(seed=s,draw=d,rule=name,window=idx['windows'],subject=sub,
                            condition=mix['names'],true=y,pred=probs.argmax(1)+1,score=q,accepted=keep)))
for c in cfg['protocol']['conditions']:
    kind=c['kind']; name=c['name']
    for d in ([0] if kind in cfg['deterministic'] else cfg['draws']):
        a=np.load(D/f'{name}_{d}.npz')
        for s in S:
            assert np.array_equal(a[f'logits_{s}'].argmax(1)+1,a[f'A3_{s}'])
            cal_stats(a[f'logits_{s}'],a['missing'],s,name,d)
            for m in cfg['methods']:
                p=a[f'{m}_{s}'].astype(int)
                cm=np.bincount(36*city+6*(y-1)+p-1,minlength=9*36).reshape(9,6,6)
                assert cm.sum()==len(y)
                cms.append(cm)
                F=f1_score(y,p,labels=range(1,7),average=None,zero_division=0)
                rows.append(dict(model=m,seed=s,draw=d,condition=name,family=kind,acc=(p==y).mean(),
                                 f1=F.mean(),**{f'class_{i+1}':v for i,v in enumerate(F)}))
        a.close()
for d in cfg['mixtures']:
    mix=np.load(D/f'mixture_{d}.npz')
    for s in S:
        cal_stats(mix[f'logits_{s}'],mix['missing'],s,'mixture',d)
    mix.close()
raw=pd.DataFrame(rows)
assert len(raw)==810
save(raw,'metrics')
C=np.stack(cms)
np.savez_compressed(D/'confusion.npz',matrix=C,subjects=ids)
def scores(m):
    diag=np.diagonal(m,axis1=-2,axis2=-1)
    den=m.sum(-1)+m.sum(-2)
    return np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den>0).mean(-1)
assert np.allclose(scores(C.sum(1)),raw.f1)
per=raw.groupby(['model','seed','condition','family'],sort=False)[['acc','f1']+[f'class_{i}' for i in range(1,7)]].mean().reset_index()
for key in ['acc','f1']:
    per[key+'_drop']=per.set_index(['model','seed']).index.map(per[per.condition=='clean'].set_index(['model','seed'])[key])-per[key]
save(per,'condition_by_seed')
cond=per.groupby(['model','condition'],sort=False)[per.columns[4:]].mean().reset_index()
save(cond,'conditions')
def totals(df,keys):
    g=df.groupby(keys+['family'],sort=False)['f1'].mean().unstack()
    g['robust']=g[['gaussian','missing_samples','dropout']].mean(axis=1)
    g['drop']=g.clean-g.robust
    return g
agg=totals(per,['model','seed'])
agg['clean_acc']=per[per.condition=='clean'].set_index(['model','seed']).acc
for n in ['gaussian_0.5','missing_40','drop_accelerometer','drop_gyroscope']:
    agg[n]=per[per.condition==n].set_index(['model','seed']).f1
save(agg.reset_index(),'models_by_seed')
summary=agg.groupby('model',sort=False).mean().join(agg.groupby('model',sort=False).std().add_suffix('_sd'))
save(summary.reset_index(),'models')
print((100*summary.iloc[:,:12]).round(2).to_string())
for i,subject in enumerate(ids):
    table=raw.copy()
    table['f1']=scores(C[:,i])
    subj=table.groupby(['model','family','condition'],sort=False).f1.mean().reset_index()
    bysub.append(totals(subj,['model']).assign(subject=subject).reset_index())
subjects=pd.concat(bysub)
save(subjects,'subjects')
print((subjects.pivot(index='subject',columns='model',values='robust')[['cnn_1d','A1','A2','A3']]*100).round(2))
# Paired cluster bootstrap. Each draw gives the same weight to a subject across all models and views.
weights=np.random.default_rng(872).multinomial(9,[1/9]*9,size=5000)
def boot(m):
    chosen=(raw.model==m)&(raw.family!='clean')
    meta=raw[chosen]
    w=1/(3*meta.groupby('family').family.transform('size').to_numpy())
    assert np.isclose(w.sum(),1)
    samples=C[chosen].astype(float)
    return np.concatenate([scores(np.einsum('bs,rsij->brij',batch,samples,optimize=True))@w
                           for batch in np.array_split(weights,50)])
B={m:boot(m) for m in ['cnn_1d','A1','A2','A3']}
intervals=[]
for left,right in [('A3','cnn_1d'),('A1','cnn_1d'),('A2','A1'),('A3','A2'),('A3','A1')]:
    lo,hi=np.quantile(B[left]-B[right],[.025,.975])
    intervals.append(dict(left=left,right=right,delta=summary.loc[left,'robust']-summary.loc[right,'robust'],lo=lo,hi=hi))
save(pd.DataFrame(intervals),'paired_bootstrap')
print(pd.DataFrame(intervals))
sp=pd.DataFrame(sel)
save(sp,'selective')
save(pd.concat(curves),'curves')
save(pd.concat(predictions),'selective_predictions')
ss=sp.groupby(['condition','rule'])[['coverage','risk','full','matched','aurc','nll_raw','nll_scaled']].mean()
save(ss.reset_index(),'operating_points')
print(ss.loc[['mixture','clean','drop_accelerometer','drop_gyroscope']].to_string())
print(100*cond[cond.model.isin(['A3','cnn_1d','A1','A2'])].pivot(index='condition',columns='model',values='f1'))
print('A3 clean, acc off, gyro off, rows = truth, percent')
for case in ['clean','drop_accelerometer','drop_gyroscope']:
    cm=C[(raw.model=='A3')&(raw.condition==case)].sum((0,1))
    print(np.round(cm/cm.sum(1,keepdims=True)*100,1))
print('Thresholds',[(s,frozen[str(s)]['temperature'],frozen[str(s)]['thresholds']) for s in S])
