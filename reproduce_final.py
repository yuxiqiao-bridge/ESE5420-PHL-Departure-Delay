"""Independent reconstruction from paper_final.tex, not the original experiment code."""
import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score as ap
F={'M1-linear':['minute','dow'],'M1':['hour','dow'],'M2':['hour','dow','airline'],'M3':['hour','dow','dest'],'M4':['hour','dow','airline','dest']}; F.update(kNN=F['M4'],Forest=F['M4'])
G={k:list(np.logspace(-3,2,6)) for k in F if k.startswith('M')}; G.update(kNN=[5,15,31,61,101],Forest=list(product([8,16,None],[20,100])))
PAIRS=[('M4','M1'),('M4','M2'),('M4','M3'),('Forest','M1'),('Forest','M4'),('kNN','M1'),('kNN','M4')]
def load(path):
 d=pd.read_csv(path); d=d[(d.YEAR==2025)&(d.ORIGIN=='PHL')].copy(); raw=len(d); canceled=int(d.CANCELLED.eq(1).sum()); d=d[d.CANCELLED.eq(0)].copy(); d['date']=pd.to_datetime(d.FL_DATE,errors='coerce'); t=pd.to_numeric(d.CRS_DEP_TIME,errors='coerce'); d['minute']=t//100*60+t%100; d['hour']=d.minute//60; d['dow']=d.DAY_OF_WEEK; d['airline']=d.OP_UNIQUE_CARRIER; d['dest']=d.DEST; d['y']=d.DEP_DEL15
 d=d.dropna(subset=['date','minute','dow','airline','dest','y']); d=d[d.minute.between(0,1439)&d.y.isin([0,1])].copy(); d['y']=d.y.astype(int); d['month']=d.date.dt.month; print('Counts',raw,canceled,len(d),flush=True); return d
def fit(name,param,d):
 cols=F[name]; cats=[c for c in cols if c!='minute']; prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)]+([('num',StandardScaler(),['minute'])] if 'minute' in cols else []))
 if name=='kNN':
  if len(d)>10000: d,_=train_test_split(d,train_size=10000,stratify=d.y,random_state=42)
  model=KNeighborsClassifier(n_neighbors=param,weights='uniform',metric='euclidean',n_jobs=2)
 elif name=='Forest': model=RandomForestClassifier(n_estimators=80,max_depth=param[0],min_samples_leaf=param[1],random_state=42,n_jobs=2)
 else: model=LogisticRegression(C=float(param),max_iter=1200,random_state=42)
 return make_pipeline(prep,model).fit(d[cols],d.y)
def threshold(y,p):
 return float(min(np.arange(1,100)/100,key=lambda t:5*np.sum((y==1)&(p<t))+np.sum((y==0)&(p>=t))))
def operating(y,p,t):
 h=p>=t; tp=np.sum(h&(y==1)); fp=np.sum(h&(y==0)); fn=np.sum(~h&(y==1)); tn=np.sum(~h&(y==0)); return np.array([tp/max(tp+fp,1),tp/max(tp+fn,1),2*tp/max(2*tp+fp+fn,1),h.mean(),(5*fn+fp)/len(y),tp,fp,fn,tn])
def evaluate(d,pred,thresholds,reps):
 y=d.y.to_numpy(); days=d.date.to_numpy(); groups=[np.flatnonzero(days==x) for x in np.unique(days)]; rng=np.random.default_rng(42); aps={k:ap(y,p) for k,p in pred.items()}; boots={k:[] for k in pred}; ops={k:[] for k in thresholds}; point={k:operating(y,pred[k],t) for k,t in thresholds.items()}
 for _ in range(reps):
  i=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]); yy=y[i]
  if len(np.unique(yy))<2: continue
  for k,p in pred.items(): boots[k].append(ap(yy,p[i]))
  for k,t in thresholds.items(): ops[k].append(operating(yy,pred[k][i],t))
 q=lambda a:np.quantile(a,[.025,.975],axis=0)
 scores=[dict(model=k,AP=v,low=q(boots[k])[0],high=q(boots[k])[1],prevalence=y.mean()) for k,v in aps.items()]; paired=[dict(contrast=a+' - '+b,gain=aps[a]-aps[b],low=q(np.array(boots[a])-boots[b])[0],high=q(np.array(boots[a])-boots[b])[1]) for a,b in PAIRS]; op=[]
 for k,t in thresholds.items():
  row={'model':k,'threshold':t}; ci=q(ops[k])
  for j,n in enumerate(['precision','recall','F1','share_flagged','cost','TP','FP','FN','TN']): row.update({n:point[k][j],n+'_low':ci[0,j],n+'_high':ci[1,j]})
  op.append(row)
 costs=[dict(contrast=k+' - M1',gain=point[k][4]-point['M1'][4],low=q(np.array(ops[k])[:,4]-np.array(ops['M1'])[:,4])[0],high=q(np.array(ops[k])[:,4]-np.array(ops['M1'])[:,4])[1]) for k in thresholds if k!='M1']
 return scores,paired,op,costs
def main():
 a=argparse.ArgumentParser(); a.add_argument('--data',default='PHL_2025_raw_departures.csv'); a.add_argument('--out',default='reproduced'); a.add_argument('--bootstrap',type=int,default=1500); a.add_argument('--score-test',action='store_true',help='Reproduce already-reported test scores; never tune using test'); args=a.parse_args(); out=Path(args.out); out.mkdir(exist_ok=True,parents=True); d=load(args.data); train=d[d.month<=8]; val=d[d.month.isin([9,10])]; test=d[d.month>=11]; folds=[(train[train.month<m],train[train.month==m]) for m in range(4,9)]
 pd.DataFrame([dict(fold=i+1,train_N=len(t),validation_N=len(v),validation_month=i+4,prevalence=v.y.mean()) for i,(t,v) in enumerate(folds)]).to_csv(out/'folds.csv',index=False); pd.DataFrame([dict(period=k,N=len(v),prevalence=v.y.mean()) for k,v in [('train',train),('validation',val),('test',test)]]).to_csv(out/'counts.csv',index=False)
 grid=[]; selected=[]; fitted={}; vp={}
 for name,params in G.items():
  best=-1
  for p in params:
   scores=[ap(v.y,fit(name,p,t).predict_proba(v[F[name]])[:,1]) for t,v in folds]; mean=np.mean(scores); grid.append(dict(model=name,setting=str(p),mean_AP=mean,sd_AP=np.std(scores,ddof=1),**{f'fold_{i+1}':x for i,x in enumerate(scores)}))
   if mean>best: best=mean; bp=p; bs=scores
  fitted[name]=fit(name,bp,train); vp[name]=fitted[name].predict_proba(val[F[name]])[:,1]; selected.append(dict(model=name,setting=str(bp),mean_AP=best,sd_AP=np.std(bs,ddof=1),validation_AP=ap(val.y,vp[name]))); print(selected[-1],flush=True); pd.DataFrame(selected).to_csv(out/'selected.csv',index=False); pd.DataFrame(grid).to_csv(out/'grid.csv',index=False)
 lead=max(['M4','kNN','Forest'],key=lambda k:ap(val.y,vp[k])); thresholds={k:threshold(val.y.to_numpy(),vp[k]) for k in dict.fromkeys(['M1','M4',lead])}; (out/'frozen.json').write_text(json.dumps(dict(selected=selected,leader=lead,thresholds=thresholds),indent=2))
 for period,frame,pred in [('validation',val,vp)]+([('test',test,{k:m.predict_proba(test[F[k]])[:,1] for k,m in fitted.items()})] if args.score_test else []):
  for name,rows in zip(['AP','paired','operating','paired_cost'],evaluate(frame,pred,thresholds,args.bootstrap)): pd.DataFrame(rows).to_csv(out/f'{period}_{name}.csv',index=False)
if __name__=='__main__': main()
