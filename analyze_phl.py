"""Recompute the PHL 2025 delay experiments from a repository CSV.

Usage: python analyze_phl.py tune --data PHL_2025_raw_departures.csv
       python analyze_phl.py test --data PHL_2025_raw_departures.csv
The test command requires the frozen tuning.json produced by tune.
"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_SOURCE=Path(__file__).parent/'PHL_2025_raw_departures.csv'
OUT=Path(__file__).parent/'analysis_output'
SEED=42
CS=[.001,.01,.1,1.,10.,100.]
KS=[5,15,31,61,101]
RF_GRID=[(depth,leaf) for depth in (8,16,None) for leaf in (20,100)]
FEATURES={
    'M1':['HOUR','DOW'],
    'M2':['HOUR','DOW','AIRLINE'],
    'M3':['HOUR','DOW','DEST'],
    'M4':['HOUR','DOW','AIRLINE','DEST'],
    'M1_linear':['SCHED_MIN','DOW'],
}

def load(months, source=None):
    source=Path(source or DATA_SOURCE)
    if source.is_dir():
        parts=[pd.read_csv(source/f'T_ONTIME_REPORTING {month}月.csv',low_memory=False) for month in months]
        d=pd.concat(parts,ignore_index=True)
    else:
        if not source.is_file():raise FileNotFoundError(f'Data CSV not found: {source}')
        d=pd.read_csv(source,low_memory=False)
    names={re.sub(r'[^A-Z0-9]','',str(c).upper()):c for c in d.columns}
    required={'YEAR':'YEAR','MONTH':'MONTH','DAYOFMONTH':'DAY_OF_MONTH',
              'DAYOFWEEK':'DAY_OF_WEEK','ORIGIN':'ORIGIN','DEST':'DEST',
              'CRSDEPTIME':'CRS_DEP_TIME','DEPDEL15':'DEP_DEL15','CANCELLED':'CANCELLED'}
    carrier=names.get('OPUNIQUECARRIER') or names.get('REPORTINGAIRLINE') or names.get('UNIQUECARRIER')
    missing=[k for k in required if k not in names]
    if missing or carrier is None:raise ValueError(f'Missing required data columns: {missing}; carrier={carrier}')
    rename={names[k]:v for k,v in required.items()}
    rename[carrier]='OP_UNIQUE_CARRIER'
    d=d.rename(columns=rename)
    for col in ['YEAR','MONTH','DAY_OF_MONTH','DAY_OF_WEEK','CANCELLED','DEP_DEL15']:
        d[col]=pd.to_numeric(d[col],errors='coerce')
    d=d.loc[d.MONTH.isin(months)].copy()
    d=d.loc[(d.YEAR==2025)&(d.ORIGIN=='PHL')&(d.CANCELLED==0)].copy()
    d=d.dropna(subset=['CRS_DEP_TIME','DAY_OF_WEEK','OP_UNIQUE_CARRIER','DEST','DEP_DEL15'])
    raw=pd.to_numeric(d.CRS_DEP_TIME,errors='coerce')
    d['SCHED_MIN']=(raw//100)*60+(raw%100)
    d=d.loc[d.SCHED_MIN.between(0,1439)&d.DEP_DEL15.isin([0,1])].copy()
    d['HOUR']=(d.SCHED_MIN//60).astype(int).astype(str)
    d['DOW']=d.DAY_OF_WEEK.astype(int).astype(str)
    d['AIRLINE']=d.OP_UNIQUE_CARRIER.astype(str)
    d['DATE']=pd.to_datetime(dict(year=d.YEAR,month=d.MONTH,day=d.DAY_OF_MONTH))
    d['Y']=d.DEP_DEL15.astype(int)
    return d.reset_index(drop=True)

def prep(name):
    cols=FEATURES[name]
    if name=='M1_linear':
        return ColumnTransformer([('num',StandardScaler(),['SCHED_MIN']),
                                  ('cat',OneHotEncoder(handle_unknown='ignore'),['DOW'])])
    return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cols)])

def logistic(train,ev,name,C):
    trans=prep(name)
    x=trans.fit_transform(train[FEATURES[name]])
    z=trans.transform(ev[FEATURES[name]])
    mdl=LogisticRegression(C=float(C),max_iter=1000,solver='lbfgs')
    mdl.fit(x,train.Y)
    return mdl.predict_proba(z)[:,1]

def sample(d,n=10000):
    if len(d)<=n:return d
    # Fixed seed stratified sample from preceding dates only.
    frac=n/len(d)
    return d.groupby('Y',group_keys=False).sample(frac=frac,random_state=SEED).reset_index(drop=True)

def knn_all(train,ev):
    sub=sample(train)
    trans=prep('M4')
    x=trans.fit_transform(sub[FEATURES['M4']]); z=trans.transform(ev[FEATURES['M4']])
    nn=NearestNeighbors(n_neighbors=max(KS),metric='euclidean',algorithm='brute',n_jobs=2)
    nn.fit(x)
    out={k:[] for k in KS}
    yy=sub.Y.to_numpy()
    for start in range(0,len(ev),800):
        _,ix=nn.kneighbors(z[start:start+800])
        cum=np.cumsum(yy[ix],axis=1)
        for k in KS:out[k].extend((cum[:,k-1]/k).tolist())
    return {k:np.array(v) for k,v in out.items()},len(sub)

def forest(train,ev,depth,leaf):
    trans=prep('M4')
    x=trans.fit_transform(train[FEATURES['M4']]); z=trans.transform(ev[FEATURES['M4']])
    mdl=RandomForestClassifier(n_estimators=80,max_depth=depth,min_samples_leaf=leaf,
                               random_state=SEED,n_jobs=2)
    mdl.fit(x,train.Y)
    return mdl.predict_proba(z)[:,1]

def boot(d,pred,reps=1500):
    days,inv=np.unique(d.DATE.to_numpy(),return_inverse=True)
    groups=[np.flatnonzero(inv==i) for i in range(len(days))]
    y=d.Y.to_numpy(); rng=np.random.default_rng(SEED)
    vals={k:[] for k in pred}
    pairs=[('M4','M1'),('M4','M2'),('M4','M3'),('RF','M4'),('kNN','M4')]
    diffs={f'{a}-{b}':[] for a,b in pairs if a in pred and b in pred}
    for _ in range(reps):
        draw=rng.integers(len(days),size=len(days))
        ix=np.concatenate([groups[i] for i in draw])
        if len(np.unique(y[ix]))<2:continue
        aps={k:average_precision_score(y[ix],v[ix]) for k,v in pred.items()}
        for k,v in aps.items():vals[k].append(v)
        for a,b in pairs:
            if a in aps and b in aps:diffs[f'{a}-{b}'].append(aps[a]-aps[b])
    ci={k:[float(x) for x in np.quantile(v,[.025,.975])] for k,v in vals.items()}
    delta={k:[float(x) for x in np.quantile(v,[.025,.975])] for k,v in diffs.items()}
    return ci,delta,len(next(iter(vals.values())))

def tune():
    t0=time.time()
    d=load(range(1,11)); train=d.loc[d.MONTH<=8].copy(); val=d.loc[d.MONTH.isin([9,10])].copy()
    assert (len(train),len(val))==(63393,17446)
    folds=[(train.loc[train.MONTH<m],train.loc[train.MONTH==m]) for m in range(4,9)]
    result={'folds':[{'train_end_month':m-1,'validation_month':m,'n':len(v),'prevalence':float(v.Y.mean())} for m,(_,v) in zip(range(4,9),folds)],
            'train_n':len(train),'train_prevalence':float(train.Y.mean()),
            'val_n':len(val),'val_prevalence':float(val.Y.mean()),'logistic':{},'kNN':{},'RF':{}}
    valpred={}
    for name in FEATURES:
        scores=[]
        for C in CS:
            fold_ap=[average_precision_score(v.Y,logistic(t,v,name,C)) for t,v in folds]
            scores.append({'C':C,'fold_ap':fold_ap,'mean_ap':float(np.mean(fold_ap))})
            print('LR',name,C,round(scores[-1]['mean_ap'],5),flush=True)
        chosen=max(scores,key=lambda x:x['mean_ap'])
        valpred[name]=logistic(train,val,name,chosen['C'])
        result['logistic'][name]={'grid':scores,'selected_C':chosen['C'],'cv_ap':chosen['mean_ap'],
                                  'val_ap':float(average_precision_score(val.Y,valpred[name]))}
    knn_fold={k:[] for k in KS}; knn_ns=[]
    for m,(t,v) in zip(range(4,9),folds):
        pp,n=knn_all(t,v);knn_ns.append(n)
        for k in KS:knn_fold[k].append(float(average_precision_score(v.Y,pp[k])))
        print('kNN fold',m,{k:round(knn_fold[k][-1],5) for k in KS},flush=True)
    kbest=max(KS,key=lambda k:np.mean(knn_fold[k]))
    pred,n=knn_all(train,val);valpred['kNN']=pred[kbest]
    result['kNN']={'grid':[{'k':k,'fold_ap':knn_fold[k],'mean_ap':float(np.mean(knn_fold[k]))} for k in KS],
                   'selected_k':kbest,'subsample_cap':10000,'fold_sample_n':knn_ns,'final_sample_n':n,
                   'cv_ap':float(np.mean(knn_fold[kbest])),'val_ap':float(average_precision_score(val.Y,valpred['kNN']))}
    rf_scores=[]
    for depth,leaf in RF_GRID:
        fold_ap=[]
        for m,(t,v) in zip(range(4,9),folds):
            p=forest(t,v,depth,leaf)
            fold_ap.append(float(average_precision_score(v.Y,p)))
            print('RF',depth,leaf,m,round(fold_ap[-1],5),flush=True)
        rf_scores.append({'max_depth':depth,'min_samples_leaf':leaf,'fold_ap':fold_ap,'mean_ap':float(np.mean(fold_ap))})
    rbest=max(rf_scores,key=lambda x:x['mean_ap'])
    valpred['RF']=forest(train,val,rbest['max_depth'],rbest['min_samples_leaf'])
    result['RF']={'grid':rf_scores,'selected_depth':rbest['max_depth'],'selected_leaf':rbest['min_samples_leaf'],
                  'cv_ap':rbest['mean_ap'],'val_ap':float(average_precision_score(val.Y,valpred['RF']))}
    result['method_selected']=max(['M4','kNN','RF'],key=lambda k:average_precision_score(val.Y,valpred[k]))
    p=valpred[result['method_selected']];y=val.Y.to_numpy()
    thresholds=np.arange(.01,1,.01)
    costs=[int(5*np.sum((y==1)&(p<t))+np.sum((y==0)&(p>=t))) for t in thresholds]
    result['threshold']={'model':result['method_selected'],'cost_ratio':5,'selected':float(thresholds[int(np.argmin(costs))])}
    ci,diff,b=boot(val,valpred)
    result['val_bootstrap']={'reps':b,'ci':ci,'paired_ci':diff}
    result['val_ap']={k:float(average_precision_score(val.Y,p)) for k,p in valpred.items()}
    result['elapsed_sec']=time.time()-t0
    (OUT/'tuning.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'validation_predictions.npz',Y=y,DATE=val.DATE.to_numpy(dtype='datetime64[D]'),**valpred)
    print('TUNING FROZEN',result['method_selected'],result['threshold'],'elapsed',result['elapsed_sec'],flush=True)

def test():
    pth=OUT/'tuning.json'
    if not pth.exists():raise RuntimeError('No frozen tuning configuration')
    frozen=json.loads(pth.read_text(encoding='utf-8'))
    train=load(range(1,9));test=load([11,12]);assert len(test)==14641
    pred={name:logistic(train,test,name,frozen['logistic'][name]['selected_C']) for name in FEATURES}
    knn_p,n=knn_all(train,test);pred['kNN']=knn_p[frozen['kNN']['selected_k']]
    pred['RF']=forest(train,test,frozen['RF']['selected_depth'],frozen['RF']['selected_leaf'])
    ci,diff,b=boot(test,pred)
    result={'test_n':len(test),'test_prevalence':float(test.Y.mean()),
            'monthly_prevalence':{str(int(m)):float(v) for m,v in test.groupby('MONTH').Y.mean().items()},
            'ap':{k:float(average_precision_score(test.Y,p)) for k,p in pred.items()},
            'bootstrap':{'reps':b,'ci':ci,'paired_ci':diff},'frozen_config_file':'tuning.json'}
    name=frozen['method_selected'];threshold=frozen['threshold']['selected']
    yhat=(pred[name]>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(test.Y,yhat,labels=[0,1]).ravel()
    result['operating_point']={'model':name,'threshold':threshold,'precision':float(precision_score(test.Y,yhat)),
                               'recall':float(recall_score(test.Y,yhat)),'f1':float(f1_score(test.Y,yhat)),
                               'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
    (OUT/'test_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'test_predictions.npz',Y=test.Y.to_numpy(),DATE=test.DATE.to_numpy(dtype='datetime64[D]'),**pred)
    print('FINAL TEST SCORED ONCE',json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['tune','test'])
    parser.add_argument('--data',type=Path,default=DATA_SOURCE)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    DATA_SOURCE=args.data
    OUT=args.out
    OUT.mkdir(parents=True,exist_ok=True)
    globals()[args.stage]()
