"""Reproduce historical marker calls and export fold-specific expression proxies.
Run from project root. No clinical receptor status is inferred or asserted.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
GENES=['ESR1','PGR','ERBB2']
def fit_calls(x, train):
    threshold=x.loc[list(train)].mean()
    return x.gt(threshold), threshold

def main():
    p=argparse.ArgumentParser(); p.add_argument('--markers',default='major_revision/00_provenance/receptor_marker_expression.tsv'); p.add_argument('--samples',default='data/geo/gse15852/sample_sheet_fixed.csv'); p.add_argument('--historical',default='work/summary/patient_summary_with_histology.tsv'); p.add_argument('--out',default='major_revision/03_results/receptor_audit'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(a.markers,sep='\t',index_col=0); s=pd.read_csv(a.samples); h=pd.read_csv(a.historical,sep='\t').set_index('patient_id')
    assert x.index.is_unique and x.columns.is_unique and s.sample_id.is_unique
    assert set(x.columns)==set(s.sample_id) and len(s)==86
    t=s.loc[s.condition.eq('tumor')]; n=s.loc[s.condition.eq('normal')]; assert len(t)==len(n)==43 and t.patient_id.is_unique and n.patient_id.is_unique and set(t.patient_id)==set(n.patient_id)
    x=x.loc[GENES,t.sample_id].T; x.index=t.patient_id; x=x.sort_index(); assert np.isfinite(x.to_numpy()).all()
    assert h.index.is_unique and set(h.index)==set(x.index)
    old,threshold=fit_calls(x,x.index); historical=h.loc[x.index,['er','pr','her2']]; assert historical.isin(['+','−','-']).all().all()
    assert np.array_equal(old.to_numpy(),historical.eq('+').to_numpy())
    rows=[]; thresholds=[]
    for outer in x.index:
        donors=x.index.drop(outer)
        for inner in [None,*donors]:
            train=donors if inner is None else donors.drop(inner)
            calls,th=fit_calls(x,train); key={'outer_patient':outer,'inner_patient':inner or '', 'n_train':len(train)}
            thresholds.append(dict(key,**th.to_dict()))
            for patient in (list(donors)+[outer] if inner is None else list(train)+[inner]):
                er,pr,her2=map(bool,calls.loc[patient]); hr=er or pr
                rows.append(dict(key,patient_id=patient,role='test' if patient==(outer if inner is None else inner) else 'train',ER_proxy=int(er),PR_proxy=int(pr),HER2_proxy=int(her2),HR_proxy=int(hr),group_proxy='HER2_high' if her2 else ('HR_high_HER2_low' if hr else 'all_three_low')))
    r=pd.DataFrame(rows); f=pd.DataFrame(thresholds); test=r.loc[r.inner_patient.eq('') & r.role.eq('test')].set_index('patient_id').loc[x.index]; changes=int((test[['ER_proxy','PR_proxy','HER2_proxy']].to_numpy()!=old.to_numpy()).sum())
    x.to_csv(out/'tumor_markers.csv'); r.to_csv(out/'fold_proxy_calls.csv',index=False); f.to_csv(out/'fold_thresholds.csv',index=False); test.to_csv(out/'outer_test_proxies.csv');
    info={'command':[sys.executable,*sys.argv],'input_sha256':{k:hashlib.sha256(Path(getattr(a,k)).read_bytes()).hexdigest() for k in ['markers','samples','historical']},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'versions':{'pandas':pd.__version__,'numpy':np.__version__},'historical_thresholds':threshold.to_dict(),'historical_matches':129,'outer_test_changes':changes,'folds':len(f),'rows':len(r),'group_counts':test.group_proxy.value_counts().to_dict(),'limitation':'Above-training-mean expression proxies, not measured receptor status or clinical eligibility.'}; (out/'run_info.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info,indent=2))
if __name__=='__main__': main()
