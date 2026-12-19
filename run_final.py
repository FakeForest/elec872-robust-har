"""Locked evaluation on official UCI HAR holdout, using stages 1-3 implementations."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import hashlib, json, joblib, torch
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from har_data import Standardizer, load_official_split, split_training_windows, corrupt, Corruption
from baseline_models import MODEL_NAMES, DEEP_MODELS, fit_classical, fit_neural, predict, MAX_EPOCHS
from robust_har import VARIANTS, InputPreparation, train_variant, paired_mixture, logits_for
from selective_har import score_predictions, nll, TARGET_COVERAGE, MISSING_PENALTY

out = Path('results/stage4')
out.mkdir(exist_ok=True, parents=True)
def dump(name, data):
    (out/name).write_text(json.dumps(data,indent=2), encoding='utf8')

archive=Path('data/uci-har-official.zip')
protocol=json.loads(Path('protocol.json').read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(archive)==protocol['archive_sha256']
seeds=[872,1872,2872]
draws=[3872,4872,5872]
mixes=[6872,7872,8872]
methods=list(MODEL_NAMES)+list(VARIANTS)
config=dict(protocol=protocol,methods=methods,train=seeds,draws=draws,mixtures=mixes,calibration_seed=873,
            primary='A3 minus cnn_1d, equal weight of 3 corrupted families, mean over draws within condition, then conditions within family, then training seeds',
            secondary='A3 confidence vs penalty, error at ranked 90% and coverage/error at calibration thresholds',
            target=TARGET_COVERAGE,penalty=MISSING_PENALTY,deterministic=['clean','dropout'],
            hashes={p:sha(p) for p in ['har_data.py','baseline_models.py','robust_har.py','selective_har.py','run_final.py']})
dump('design.json',config)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)
torch.backends.cudnn.benchmark=False
torch.use_deterministic_algorithms(True)
train=load_official_split(archive,'train')
groups=split_training_windows(train,protocol['subjects'])
fit,val,cal=[groups[k] for k in ('fit','validation','calibration')]
conditions=[Corruption(**entry) for entry in protocol['conditions']]
st=Standardizer.fit(fit.values)
prep=InputPreparation.fit(fit.values,st)
def clean(w):
    return st.transform(w.values,np.zeros_like(w.values,bool))
x,v=clean(fit),clean(val)
cx,cm,cn=paired_mixture(cal.values,conditions,st.std,873,.25)
ci=prep.transform(cx,cm,VARIANTS['A3'])
models={}
records={}
print('Fitting on',device,flush=True)
for s in seeds:
    folder=out/str(s)
    folder.mkdir(exist_ok=True)
    models[s]={}
    history={}
    for m in methods:
        if m in VARIANTS:
            vi=prep.transform(val.values,np.zeros_like(val.values,bool),VARIANTS[m])
            model,h=train_variant(prep,VARIANTS[m],fit,val,vi,conditions,device,s,MAX_EPOCHS)
        elif m in DEEP_MODELS:
            model,h=fit_neural(m,x,fit.activity_ids,v,val.activity_ids,s,device,MAX_EPOCHS)
        else:
            model=fit_classical(m,x,fit.activity_ids,s,4)
            h={}
        if h:
            torch.save({k:t.detach().cpu() for k,t in model.state_dict().items()},folder/(m+'.pt'))
        else:
            joblib.dump(model,folder/(m+'.joblib'),compress=3)
        models[s][m]=model
        history[m]=h
        print(s,m,h.get('selected_epoch','fit'),flush=True)
    z=logits_for(models[s]['A3'],ci,device)
    opt=minimize_scalar(lambda logt:nll(z,cal.activity_ids,np.exp(logt)),bounds=(-3,3),method='bounded')
    assert opt.success
    t=float(np.exp(opt.x))
    _,_,scores=score_predictions(z,cm,t)
    k=int(np.ceil(TARGET_COVERAGE*len(z)))
    cutoffs={key:float(np.sort(a)[-k]) for key,a in scores.items()}
    records[s]=dict(temperature=t,thresholds=cutoffs,history=history)
    np.savez_compressed(folder/'calibration.npz',labels=cal.activity_ids,subjects=cal.subject_ids,
                        names=cn,logits=z,missing=cm.mean(axis=(1,2)))
dump('frozen.json',dict(training=records,mean=st.mean.tolist(),std=st.std.tolist(),
                        cutoffs=prep.cutoffs.tolist(),device=str(device),torch=torch.__version__))
print('All fits and calibration locked. Starting official test.',flush=True)
test=load_official_split(archive,'test')
assert set(test.subject_ids).isdisjoint(train.subject_ids)
np.savez_compressed(out/'index.npz',labels=test.activity_ids,subjects=test.subject_ids,windows=test.window_ids)
for c in conditions:
    for d in (draws if c.kind in ('gaussian','missing_samples') else [0]):
        raw,mask=corrupt(test.values,c,st.std,d)
        inputs=st.transform(raw,mask)
        payload={}
        for m in methods:
            if m in VARIANTS:
                inputs=prep.transform(raw,mask,VARIANTS[m])
            assert np.isfinite(inputs).all()
            for s in seeds:
                model=models[s][m]
                if m in VARIANTS:
                    z=logits_for(model,inputs,device)
                    pred=z.argmax(axis=1)+1
                    if m=='A3':
                        payload[f'logits_{s}']=z
                else:
                    pred=predict(m,model,inputs,device)
                assert pred.shape==test.activity_ids.shape and np.isin(pred,range(1,7)).all()
                payload[f'{m}_{s}']=pred.astype('uint8')
        np.savez_compressed(out/f'{c.name}_{d}.npz',**payload,missing=mask.mean(axis=(1,2)))
        print('Scored',c.name,d,flush=True)
for d in mixes:
    raw,mask,names=paired_mixture(test.values,conditions,st.std,d,.25)
    inputs=prep.transform(raw,mask,VARIANTS['A3'])
    np.savez_compressed(out/f'mixture_{d}.npz',names=names,missing=mask.mean(axis=(1,2)),
                       **{f'logits_{s}':logits_for(models[s]['A3'],inputs,device) for s in seeds})
print('Completed 810 paired model-condition runs and 9 selective mixtures.',flush=True)
