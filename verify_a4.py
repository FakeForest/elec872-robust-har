"""Recompute scores, verify saved metrics and resample held-out participants in pairs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
D=Path('results/a4')
P=json.loads((D/'frozen.json').read_text())
plan=json.loads((D/'plan.json').read_text())
res=pd.read_csv(D/'runs.csv')
assert len(res)==720 and len(pd.read_csv(D/'participant_check.csv'))==72
def rebuild(a,m,s):
    par=P[m+'_'+str(s)]
    x=a[m+'_'+str(s)].astype('float64')
    pred=x.argmax(1)
    conf=1/np.exp((x-x.max(1,keepdims=True))/par['T']).sum(1)
    f=a['frac']
    return pred+1!=a['y'],{'confidence':conf,'fixed':conf-.1*f.sum(1),
        'sensor':conf-(f*par['sensor']).sum(1),
        'A4':conf-(f*np.asarray(par['A4'])[pred]).sum(1)}
with np.load(D/'calibration.npz') as a:
    assert set(a['sub'])=={7,25,27}
    for key,param in P.items():
        e,Q=rebuild(a,*key.split('_'))
        for r,q in Q.items():
            assert abs(np.sort(q)[-984]-param['cut'][r])<1e-8
for (c,d),g in res.groupby(['condition','draw']):
    with np.load(D/f'{c}_{d}.npz') as a:
        assert len(g)==24 and len(a['y'])==2947
        for (m,s),h in g.groupby(['model','seed']):
            e,Q=rebuild(a,m,s)
            for row in h.itertuples():
                q=Q[row.rule]
                assert row.wrong_top==e[np.argsort(-q,kind='stable')[:2653]].sum()
                accept=q>=row.cutoff-1e-13
                assert accept.sum()==row.accepted and e[accept].sum()==row.wrong
                assert abs(row.risk90-row.wrong_top/2653)<1e-10
mix=res[res.condition=='mixture']
print(mix.groupby(['model','rule']).wrong_top.sum())
prev=pd.read_csv('results/stage4/operating_points.csv')
for name,rule in [('confidence','confidence'),('fixed','confidence_with_missing_penalty')]:
    old=prev[(prev.condition=='mixture')&(prev.rule==rule)].iloc[0]
    row=mix[(mix.model=='A3')&(mix.rule==name)]
    assert np.allclose([old.matched,old.risk,old.coverage],[row.risk90.mean(),row.risk.mean(),row.coverage.mean()])
W=np.random.default_rng(872).multinomial(9,[1/9]*9,5000).astype(np.int32)
def boot(idx,err,q):
    # Count replicates of each original row, respecting stable order. At the boundary,
    # retain only as many copies of the last selected row as needed to reach ceil(.9*N).
    rank=np.argsort(-q,kind='stable')
    ix=idx[rank]
    wrong=err[rank].astype(np.int32)
    vals=[]
    for w in np.array_split(W,25):
        freq=w[:,ix]
        cum=freq.cumsum(1,dtype=np.int32)
        k=np.ceil(cum[:,-1]*.9).astype(int)
        j=(cum>=k[:,None]).argmax(1)
        sel=np.arange(len(j)),j
        n=(freq*wrong).cumsum(1,dtype=np.int32)[sel]-(cum[sel]-k)*wrong[j]
        vals.append(n/k)
    return np.concatenate(vals)
out={}
for d in plan['paired_mixtures']:
    with np.load(D/f'mixture_{d}.npz') as a:
        ids,idx=np.unique(a['sub'],return_inverse=True)
        assert len(ids)==9
        for m in ['A1','A3']:
            for s in plan['train']:
                e,Q=rebuild(a,m,s)
                for r in ['confidence','A4']:
                    out.setdefault((m,r),[]).append(boot(idx,e,Q[r]))
def point(key):
    return mix[(mix.model==key[0])&(mix.rule==key[1])].risk90.mean()
pairs=[]
for i,j in [(('A1','A4'),('A1','confidence')),(('A3','A4'),('A3','confidence')),
            (('A1','confidence'),('A3','confidence'))]:
    delta=np.mean(out[i],0)-np.mean(out[j],0)
    lo,hi=np.quantile(delta,[.025,.975])
    pairs.append(dict(left='+'.join(i),right='+'.join(j),difference=point(i)-point(j),lo=lo,hi=hi))
print(pd.DataFrame(pairs).to_string(index=False))
pd.DataFrame(pairs).to_csv(D/'paired_bootstrap.csv',index=False)
print('PASS: calibration thresholds, 720 paired operating points, control results.')

