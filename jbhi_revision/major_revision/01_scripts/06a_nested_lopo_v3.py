"""Nested patient-held-out reference retrieval and proxy agreement. Run from project root."""
import argparse, hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from itertools import product
from scipy.optimize import minimize
from scipy.special import expit
import scipy
from threadpoolctl import threadpool_limits

class DeterministicEN:
    def __init__(self,C,alpha): self.C=C; self.alpha=alpha
    def fit(self,X,y):
        X=np.asarray(X,dtype=np.float64); self.pre=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()); X=np.ascontiguousarray(self.pre.fit_transform(X),dtype=np.float64); y=np.asarray(y,dtype=float); n,d=X.shape
        counts=np.bincount(y.astype(int),minlength=2); w=n/(2*counts[y.astype(int)]); w=w/w.sum(); l1=self.alpha/(self.C*n); l2=(1-self.alpha)/(self.C*n)
        def objective(t):
            b=t[:d]-t[d:2*d]; q=X@b+t[-1]; e=w*(expit(q)-y); g=X.T@e+l2*b
            loss=np.dot(w,np.logaddexp(0,q)-y*q)+l1*np.sum(t[:2*d])+.5*l2*np.dot(b,b)
            return loss,np.r_[g+l1,-g+l1,e.sum()]
        with threadpool_limits(limits=1):
            r=minimize(objective,np.zeros(2*d+1),jac=True,method="L-BFGS-B",bounds=[(0,None)]*(2*d)+[(None,None)],options={"maxiter":2000,"ftol":1e-16,"gtol":1e-9,"maxls":50})
            # Canonicalize split variables and polish with a second constrained solver.
            b=r.x[:d]-r.x[d:2*d]
            start=np.r_[np.maximum(b,0),np.maximum(-b,0),r.x[-1]]
            r=minimize(objective,start,jac=True,method="SLSQP",bounds=[(0,None)]*(2*d)+[(None,None)],options={"maxiter":2000,"ftol":1e-14})
            _,g=objective(r.x)
        pg=g.copy(); pg[:2*d]=np.where(r.x[:2*d]<=1e-10,np.minimum(g[:2*d],0),g[:2*d]); self.kkt=float(np.max(np.abs(pg)))
        if not r.success or self.kkt>1e-6: raise RuntimeError(f"EN optimization failed: {r.message}; KKT={self.kkt}; C={self.C}; alpha={self.alpha}")
        self.coef=r.x[:d]-r.x[d:2*d]; self.intercept=r.x[-1]; self.n_iter=int(r.nit); return self
    def predict_proba(self,X):
        p=expit(self.pre.transform(np.asarray(X,dtype=np.float64))@self.coef+self.intercept); return np.column_stack([1-p,p])


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def z(x):
    s=x.std(ddof=0)
    return ((x-x.mean())/s if s>0 else x*0).fillna(0)
def mm(x):
    lo,hi=x.min(),x.max()
    return (x-lo)/(hi-lo) if hi>lo else np.zeros_like(x)
def auc(y,s): return roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan
def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['shared','compat'],required=True); p.add_argument('--patient',default='all'); p.add_argument('--features',type=Path,default=Path('major_revision/02_experiments/proximity_full_benchmark')); p.add_argument('--labels',type=Path,default=Path('major_revision/03_results/clinical_labels/fold_labels.csv.gz')); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    files=sorted(a.features.glob('features_*.parquet')); assert len(files)==43
    lab=pd.read_csv(a.labels,keep_default_na=False); assert len(lab)==1320917
    refs=set(lab.drug); assert len(refs)==17
    data={}; names=None
    for f in files:
        d=pd.read_parquet(f).sort_values('drug').reset_index(drop=True); assert len(d)==10755 and d.drug.is_unique
        if names is None: names=d.drug.to_numpy()
        assert np.array_equal(names,d.drug.to_numpy())
        R=z(d.reversal_score); P=z(-d.prox_z); O=z(d.jaccard); b=(.6*R+.2*P+.2*O).to_numpy(); X=np.column_stack([b,d.reversal_score,d.jaccard,d.prox_z]); data[f.stem[9:]]=(X,b)
    ids=sorted(data); assert set(ids)==set(lab.patient_id); assert sum(x in refs for x in names)==17
    shared=np.isin(names,list(refs)).astype(int); lookup={n:i for i,n in enumerate(names)}
    grid=list(product([.01,.1,1,10],[.1,.5,.9])); weights=[0,.25,.5,.75,1]; seed=20261224
    meta=dict(mode=a.mode,command=sys.argv,seed=seed,grid=grid,weights=weights,objective='mean patient AUROC; skip single-class validation patients',inner='5-fold patient split' if a.mode=='shared' else 'exact LOPO',blend='patient minmax baseline and probability',hashes={str(f):sha(f) for f in files+[a.labels,Path(__file__)]},optimizer="float64 split-coefficient L-BFGS-B with SLSQP polishing; balanced weighted logistic loss; KKT <= 1e-6",versions=dict(scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__))
    (a.out/'run_info.json').write_text(json.dumps(meta,indent=2)); results=[]; fit_log=[]
    for outer in ids if a.patient=='all' else [a.patient]:
        train=[i for i in ids if i!=outer]; ol=lab[lab.outer_patient==outer]; folds=[]
        def get(pid,fl):
            X,b=data[pid]
            if a.mode=='shared': return X,b,shared,names
            t=fl[(fl.patient_id==pid)&(fl.compatibility_label>=0)].sort_values('drug'); ix=np.array([lookup[n] for n in t.drug],dtype=int); return X[ix],b[ix],t.compatibility_label.to_numpy(),names[ix]
        def fit(tr,fl,C,alpha):
            ds=[get(i,fl) for i in tr]; X=np.concatenate([v[0] for v in ds]); y=np.concatenate([v[2] for v in ds]); assert len(np.unique(y))==2
            model=DeterministicEN(C,alpha).fit(X,y)
            fit_log.append(dict(outer=outer,C=C,alpha=alpha,train_patients=';'.join(tr),iterations=model.n_iter,kkt=model.kkt))
            pd.DataFrame(fit_log).to_csv(a.out/'optimizer_checks.csv',index=False)
            return model
        if a.mode=='shared':
            for tr,va in KFold(5,shuffle=True,random_state=seed).split(train): folds.append(([train[i] for i in tr],[train[i] for i in va],None))
        else:
            for v in train: folds.append(([i for i in train if i!=v],[v],ol[ol.inner_patient==v]))
        scores=[]
        for C,alpha in grid:
            print(f"{outer}: C={C}, alpha={alpha}",flush=True)
            vals={w:[] for w in weights}
            for tr,va,fl in folds:
                assert outer not in tr+va and not set(tr)&set(va)
                m=fit(tr,fl,C,alpha)
                for v in va:
                    X,b,y,_=get(v,fl); prob=m.predict_proba(X)[:,1]
                    for w in weights: vals[w].append(auc(y,(1-w)*mm(b)+w*prob))
            for w in weights: scores.append(dict(C=C,alpha=alpha,weight=w,mean_auc=float(np.nanmean(vals[w])),valid_patients=int(np.isfinite(vals[w]).sum())))
        s=pd.DataFrame(scores).sort_values(['mean_auc','weight','C','alpha'],ascending=[False,True,True,True]); s.to_csv(a.out/f'{outer}_inner_grid.csv',index=False); best=s.iloc[0]; fl=ol[ol.inner_patient=='']; m=fit(train,fl,best.C,best.alpha); X,b,y,n=get(outer,fl); prob=m.predict_proba(X)[:,1]; blend=(1-best.weight)*mm(b)+best.weight*prob
        pred=pd.DataFrame(dict(drug=n,label=y,prior=b,ml=prob,blend=blend)); pred.to_csv(a.out/f'{outer}_predictions.csv',index=False)
        for method in ['prior','ml','blend']:
            v=pred[method]; row=dict(patient=outer,method=method,auc=auc(y,v),ap=average_precision_score(y,v) if y.sum() else np.nan,positives=int(y.sum()),candidates=len(y),C=best.C,alpha=best.alpha,weight=best.weight)
            if a.mode=='shared':
                rank=pred.sort_values([method,'drug'],ascending=[False,True]); row.update({f'hit{k}':int(rank.label.head(k).any()) for k in [10,25,50]})
            results.append(row)
        pd.DataFrame(results).to_csv(a.out/'per_patient.csv',index=False); print(outer,best.to_dict(),flush=True)
    r=pd.DataFrame(results); print(r.groupby('method').auc.agg(['count','mean','median'])); r.groupby('method').auc.agg(['count','mean','median']).to_csv(a.out/'summary.csv')
if __name__=='__main__': main()
