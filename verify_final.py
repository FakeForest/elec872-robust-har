"""Independent checks for stage 4 predictions, tables, calibration and headline metrics."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
D=Path('results/stage4')
design=json.loads((D/'design.json').read_text())
frozen=json.loads((D/'frozen.json').read_text())['training']
for p,h in design['hashes'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
idx=np.load(D/'index.npz')
y=idx['labels']
assert len(y)==2947 and set(idx['subjects'])=={2,4,9,10,12,13,18,20,24}
m=pd.read_csv(D/'metrics.csv')
assert len(m)==810 and m[['model','seed','condition','draw']].duplicated().sum()==0
for (c,d),rows in m.groupby(['condition','draw']):
    with np.load(D/f'{c}_{d}.npz') as a:
        assert len(rows)==30
        for r in rows.itertuples():
            pred=a[f'{r.model}_{r.seed}']
            assert abs(r.f1-f1_score(y,pred,average='macro'))<1e-8
            assert abs(r.acc-np.mean(y==pred))<1e-8
models=pd.read_csv(D/'models.csv').set_index('model')
for model,df in m.groupby('model'):
    b=df.groupby(['seed','family','condition']).f1.mean().groupby(level=[0,1]).mean().unstack()
    v=b.drop(columns='clean').mean(axis=1)
    assert np.allclose([v.mean(),v.std(),b.clean.mean()],models.loc[model,['robust','robust_sd','clean']])
def scores(data,t):
    z=data.astype('float64')/t
    return softmax(z,axis=1).max(axis=1)
points=pd.read_csv(D/'selective.csv')
for s,f in frozen.items():
    cal=np.load(D/s/'calibration.npz')
    assert set(cal['subjects'])=={7,25,27}
    for rule,cut in f['thresholds'].items():
        weight=0 if rule=='confidence' else .20
        p=scores(cal['logits'],f['temperature'])-weight*cal['missing']
        assert np.isclose(np.sort(p)[-984],cut)
        for d in design['mixtures']:
            mi=np.load(D/f'mixture_{d}.npz')
            logits=mi['logits_'+s]
            q=scores(logits,f['temperature'])-weight*mi['missing']
            wrong=(logits.argmax(1)+1!=y)
            row=points[(points.condition=='mixture')&(points.rule==rule)&(points.seed==int(s))&(points.draw==d)].iloc[0]
            assert row.accepted==(q>=cut).sum() and row.errors==wrong[q>=cut].sum()
            assert np.isclose(row.matched,wrong[np.argsort(-q,kind='stable')[:2653]].mean())
            mi.close()
    cal.close()
ops=points[points.condition=='mixture'].groupby('rule')[['coverage','risk','full','matched']].mean()
print(ops.to_string())
assert np.allclose(ops.values,[[.8822,.0545,.0983,.0597],[.8838,.0548,.0983,.0599]],atol=.000051)
assert np.allclose(models.loc[['cnn_1d','A1','A2','A3'],'robust'],[.8050,.8980,.8965,.8929],atol=.000051)
print('PASS: 810 evaluation rows, 2387070 classifications, 3 calibration sets, 9 mixed streams and 18 rule evaluations.')

