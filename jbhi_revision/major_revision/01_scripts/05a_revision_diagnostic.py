"""Reproduce exploratory proximity diagnostics; run from project root."""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
import sklearn
from sklearn.metrics import roc_auc_score

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x, mode):
    x=x.astype(float); lo=x.min(); hi=x.max(); sd=x.std(ddof=0)
    return ((x-x.mean())/sd if mode=='z' and sd>0 else (x-lo)/(hi-lo) if mode=='minmax' and hi>lo else x*0).fillna(0)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--original',type=Path,default=Path('work/features_gpu')); p.add_argument('--corrected',type=Path,default=Path('major_revision/02_experiments/proximity_full_benchmark')); p.add_argument('--labels',type=Path,default=Path('data/validation/breast_cancer_drugs.tsv')); p.add_argument('--out',type=Path,default=Path('major_revision/03_results/proximity_diagnostic')); p.add_argument('--csv-audit',action='store_true',help='Use archived original CSVs; skips binary integrity checks'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    files=sorted(a.original.glob('features_*.csv' if a.csv_audit else 'features_*.parquet')); assert len(files)==43
    labels=set(pd.read_csv(a.labels,sep='\t').drug_name.str.lower().str.strip()); rows=[]; checks=[]; hashes={str(a.labels):sha(a.labels),str(Path(__file__)):sha(Path(__file__))}; universe=None
    for f in files:
        pid=f.stem.removeprefix('features_'); cp=a.corrected/f'{pid}_proximity.csv'; cfg=a.corrected/f'{pid}_config.json'; c=pd.read_csv(cp); config=json.loads(cfg.read_text()); d=pd.read_csv(f) if a.csv_audit else pd.read_parquet(f); assert len(d)==10755 and d.drug.is_unique and len(c)==884 and c.drug.is_unique and set(c.drug)<=set(d.drug)
        assert config['patient']==pid and config['n_null']==1000 and config['seed']==20261222 and c.n_null.eq(1000).all(); assert np.isfinite(c.select_dtypes('number')).all().all() and c.null_sd.gt(0).all() and c.new_raw.between(0,14).all(); np.testing.assert_allclose(c.new_z,(c.new_raw-c.null_mean)/c.null_sd,rtol=1e-10,atol=1e-10)
        if universe is None: universe=set(c.drug)
        assert universe==set(c.drug)
        for q in (f,cp,cfg): hashes[str(q)]=sha(q)
        if not a.csv_audit:
            q=a.corrected/f.name; b=pd.read_parquet(q); hashes[str(q)]=sha(q); assert sha(f)==next(v for k,v in config['inputs'].items() if k.replace('\\','/').endswith(f.name)); pd.testing.assert_frame_equal(d.drop(columns=['prox_raw','prox_z']),b.drop(columns=['prox_raw','prox_z'])); m=b.merge(c,on='drug',validate='one_to_one'); assert len(m)==884 and b.prox_z.notna().sum()==b.prox_raw.notna().sum()==884; np.testing.assert_allclose(m.prox_z,m.new_z); np.testing.assert_allclose(m.prox_raw,m.new_raw)
        d=d.merge(c[['drug','new_z']],on='drug',how='left',validate='one_to_one'); checks.append(dict(patient=pid,eligible=len(c),module_lcc=config['module_lcc'],module_graph=config['module_graph'],raw_min=c.new_raw.min(),raw_max=c.new_raw.max(),z_min=c.new_z.min(),z_max=c.new_z.max()))
        for scope,t in [('all',d),('mapped',d[d.new_z.notna()])]:
            y=t.drug.str.lower().str.strip().isin(labels); assert y.sum()==(17 if scope=='all' else 16)
            for mode in ['z','minmax']:
                R=norm(t.reversal_score,mode); O=norm(t.jaccard,mode); P=norm(-t.new_z,mode); old=norm(-t.prox_z,mode)
                for method,s in dict(R=R,P=P,targets=t.n_targets_hit,noP=.6*R+.2*O,old=.6*R+.2*O+.2*old,new=.6*R+.2*O+.2*P).items():
                    rank=pd.DataFrame({'score':s,'drug':t.drug,'y':y}).sort_values(['score','drug'],ascending=[False,True]); rows.append(dict(patient=pid,scope=scope,norm=mode,method=method,auc=roc_auc_score(y,s),hit25=int(rank.y.head(25).any()),positives=int(y.sum())))
    r=pd.DataFrame(rows); r.to_csv(a.out/'per_patient.csv',index=False); pd.DataFrame(checks).to_csv(a.out/'integrity.csv',index=False); summary=r.groupby(['scope','norm','method']).agg(median_auc=('auc','median'),mean_auc=('auc','mean'),top25=('hit25','mean')).reset_index(); summary.to_csv(a.out/'summary.csv',index=False); tests=[]
    for (scope,mode),g in r.groupby(['scope','norm']):
        w=g.pivot(index='patient',columns='method',values='auc'); delta=w.new-w.old; test=wilcoxon(delta); tests.append(dict(scope=scope,norm=mode,improved=int((delta>0).sum()),p=float(test.pvalue),statistic=float(test.statistic)))
    pd.DataFrame(tests).to_csv(a.out/'paired_tests.csv',index=False); (a.out/'run_info.json').write_text(json.dumps(dict(command=sys.argv,python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,hashes=hashes,parquet_integrity=not a.csv_audit,weights=[.6,.2,.2],tie_break='drug ascending',labels='shared historical positives; exploratory only'),indent=2)); print(summary.to_string(index=False)); print(pd.DataFrame(tests).to_string(index=False)); print('CHECKS PASSED', 'CSV ONLY' if a.csv_audit else 'INCLUDING PARQUET')
if __name__=='__main__': main()
