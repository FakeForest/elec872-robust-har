"""Exploratory A4. Run at the project root after stage 4."""
from pathlib import Path
import json,hashlib,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar, nnls
from scipy.special import softmax
from har_data import load_official_split,split_training_windows,Standardizer,Corruption,corrupt
from robust_har import InputPreparation,VARIANTS,AugmentedCNN,paired_mixture,logits_for
from selective_har import nll
D=Path('results/stage4')
O=Path('results/a4')
O.mkdir(exist_ok=True,parents=True)
cfg=json.loads((D/'design.json').read_text())
frozen=json.loads((D/'frozen.json').read_text())
S=cfg['train']; P=cfg['protocol']; models=['A1','A3']
rules=['confidence','fixed','sensor','A4']
lam=5.0
coverage=.90
def dump(fn,obj):
    (O/fn).write_text(json.dumps(obj,indent=2))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,rows):
    pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False,float_format='%.12g')
dump('plan.json',dict(status='Exploratory follow-up after viewing the stage 4 test set',
    primary='Mean accepted error at ceil(0.90*N) by stable descending score, A4 minus confidence within each backbone',
    other='Threshold coverage/risk, AURC, individual faults, paired subject bootstrap and leave-one-calibration-person-out check',
    models=models,train=S,conditions=P['conditions'],paired_mixtures=cfg['mixtures'],
    calibration=cfg['calibration_seed'],target=coverage,penalty=.20,ridge=lam,
    rule=rules,objective='NNLS residual p - correctness on within-sensor missing fractions, squared error sum + 5 times squared L2 norm, no intercept',
    hashes={str(p):sha(p) for p in [Path('run_a4.py'),D/'design.json',D/'frozen.json']+
        [D/str(s)/(m+'.pt') for m in models for s in S]}))
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark=False
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
archive=Path('data/uci-har-official.zip')
assert sha(archive)==P['archive_sha256']
groups=split_training_windows(load_official_split(archive,'train'),P['subjects'])
cal=groups['calibration']
prep=InputPreparation.fit(groups['fit'].values,Standardizer.fit(groups['fit'].values))
std=prep.standardizer.std
assert np.allclose(prep.cutoffs,frozen['cutoffs'])
conditions=[Corruption(**c) for c in P['conditions']]
nets={}
for m in models:
    for s in S:
        net=AugmentedCNN()
        net.load_state_dict(torch.load(D/str(s)/(m+'.pt'),weights_only=True,map_location='cpu'))
        nets[m,s]=net.to(device).eval()
def evaluate(x,mask,names,who,fn):
    frac=mask.reshape(len(mask),128,2,3).mean((1,3))
    data=dict(frac=frac,condition=names,y=who.activity_ids,sub=who.subject_ids,window=who.window_ids)
    for m in models:
        inputs=prep.transform(x,mask,VARIANTS[m])
        for s in S:
            data[m+'_'+str(s)]=logits_for(nets[m,s],inputs,device)
    np.savez_compressed(O/(fn+'.npz'),**data)
    return data
def mix(w,d):
    return paired_mixture(w.values,conditions,std,d,.25)
def design(z,f,t):
    p=softmax(z.astype(float)/t,axis=1)
    j=p.argmax(1)
    X=(np.eye(6)[j,:,None]*f[:,None,:]).reshape(len(j),12)
    return p.max(1),j+1,X
def apply(z,f,param):
    p,j,X=design(z,f,param['T'])
    return j,dict(confidence=p,fixed=p-.20*f.mean(1),
        sensor=p-f@np.array(param['sensor']),A4=p-X@np.ravel(param['A4']))
def fit(z,f,y):
    res=minimize_scalar(lambda u:nll(z,y,np.exp(u)),bounds=(-3,3),method='bounded')
    assert res.success
    t=float(np.exp(res.x))
    p,j,X=design(z,f,t)
    def ridge(A):
        k=A.shape[1]
        return nnls(np.vstack((A,np.sqrt(lam)*np.eye(k))),np.r_[p-(j==y),np.zeros(k)])[0]
    params=dict(T=t,sensor=ridge(f).tolist(),A4=ridge(X).reshape(6,2).tolist())
    _,scores=apply(z,f,params)
    k=int(np.ceil(len(y)*coverage))
    params['cut']={r:float(np.sort(q)[-k]) for r,q in scores.items()}
    return params
rows=[];folds=[];curves=[];weights=[]
def score(data,key,param,condition,d,select=slice(None),cv=False):
    m,s=key.split('_')
    pred,Q=apply(data[key][select],data['frac'][select],param)
    err=pred!=data['y'][select]
    k=int(np.ceil(len(err)*coverage))
    for r,q in Q.items():
        ranked=np.argsort(-q,kind='stable')
        line=err[ranked].cumsum()/np.arange(1,len(err)+1)
        accept=q>=param['cut'][r]
        record=dict(model=m,seed=int(s),draw=d,condition=condition,rule=r,N=len(q),full=err.mean(),
            k=k,wrong_top=err[ranked[:k]].sum(),risk90=line[k-1],aurc=line.mean(),
            cutoff=param['cut'][r],accepted=accept.sum(),wrong=err[accept].sum(),coverage=accept.mean(),
            risk=err[accept].mean() if accept.any() else np.nan)
        (folds if cv else rows).append(record)
        if condition=='mixture':
            curves.append(pd.DataFrame(dict(model=m,seed=int(s),draw=d,rule=r,k=np.arange(1,len(q)+1),risk=line)))
caldata=evaluate(*mix(cal,cfg['calibration_seed']),cal,'calibration')
params={}
for m in models:
    for s in S:
        key=m+'_'+str(s)
        z=caldata[key];f=caldata['frac'];y=caldata['y']
        params[key]=p=fit(z,f,y)
        for label,(ac,gy) in enumerate(p['A4'],1):
            weights.append(dict(model=m,seed=s,activity=cal.activity_names[label],acc=ac,gyro=gy,
                    sensor_acc=p['sensor'][0],sensor_gyro=p['sensor'][1],temperature=p['T']))
        if m=='A3':
            prev=frozen['training'][str(s)]
            assert np.isclose(p['T'],prev['temperature'],atol=1e-5)
            assert np.allclose([p['cut']['confidence'],p['cut']['fixed']],list(prev['thresholds'].values()))
        for person in np.unique(cal.subject_ids):
            a=cal.subject_ids!=person
            score(caldata,key,fit(z[a],f[a],y[a]),'heldout_cal',int(person),~a,True)
dump('frozen.json',params)
save('weights',weights);save('participant_check',folds)
print('Weight and threshold fits frozen. Leave-one-person-out completed.',flush=True)
test=load_official_split(archive,'test')
assert not set(test.subject_ids)&set(cal.subject_ids)
assert np.array_equal(test.activity_ids,np.load(D/'index.npz')['labels'])
for d in cfg['mixtures']:
    data=evaluate(*mix(test,d),test,f'mixture_{d}')
    with np.load(D/f'mixture_{d}.npz') as prev:
        assert np.array_equal(prev['names'],data['condition'])
        for s in S:
            assert np.allclose(prev[f'logits_{s}'],data[f'A3_{s}'],atol=1e-5)
    for key,p in params.items():
        score(data,key,p,'mixture',d)
print('Mixed logits reproduced.',flush=True)
for c in conditions:
    for d in ([0] if c.kind in cfg['deterministic'] else cfg['draws']):
        values,mask=corrupt(test.values,c,std,d)
        data=evaluate(values,mask,np.full(len(mask),c.name),test,c.name+'_'+str(d))
        with np.load(D/f'{c.name}_{d}.npz') as prev:
            for key,p in params.items():
                assert np.array_equal(data[key].argmax(1)+1,prev[key])
                score(data,key,p,c.name,d)
save('runs',rows)
save('curves',pd.concat(curves))
def summary(rows,groups):
    return pd.DataFrame(rows).groupby(groups,sort=False)[['full','risk90','coverage','risk','aurc']].mean().reset_index()
g=summary(rows,['condition','model','rule'])
save('summary',g)
print(g[g.condition.isin(['mixture','drop_accelerometer','drop_gyroscope'])].to_string(index=False))
print('Participant check',summary(folds,['model','rule']).to_string(index=False))
print('Complete.',len(rows),len(folds))

