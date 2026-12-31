"""Fold-specific receptor compatibility benchmark, NOT clinical response labels.
Unknown and unannotated drugs are excluded from the compatibility endpoint.
Run from project root after 05b. All 17 reference compounds are retained.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd
import numpy as np
RULES={**dict.fromkeys('tamoxifen toremifene fulvestrant anastrozole letrozole exemestane'.split(),'HR'),**dict.fromkeys('lapatinib neratinib'.split(),'HER2'),**dict.fromkeys('palbociclib everolimus'.split(),'HR_HER2low'),'olaparib':'unknown_BRCA',**dict.fromkeys('doxorubicin epirubicin cyclophosphamide paclitaxel docetaxel capecitabine'.split(),'broad_unknown')}
SOURCES={'HR':'https://www.cancer.gov/types/breast/treatment/hormone-therapy','HER2':'https://www.cancer.gov/types/breast/treatment/targeted-therapy','HR_HER2low':'https://www.cancer.gov/types/breast/treatment/targeted-therapy','unknown_BRCA':'https://www.cancer.gov/about-cancer/treatment/drugs/olaparib','broad_unknown':'https://www.cancer.gov/types/breast/hp/breast-treatment-pdq'}
def main():
 p=argparse.ArgumentParser(); p.add_argument('--proxies',default='major_revision/03_results/receptor_audit/fold_proxy_calls.csv'); p.add_argument('--reference',default='data/validation/breast_cancer_drugs.tsv'); p.add_argument('--out',default='major_revision/03_results/clinical_labels'); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 r=pd.read_csv(a.proxies,keep_default_na=False); ref=pd.read_csv(a.reference,sep='\t'); assert set(RULES)<=set(ref.drug_name); keys=['outer_patient','inner_patient','patient_id']; assert not r.duplicated(keys).any(); assert len(r)==77701 and r.groupby(keys[:2]).ngroups==1849
 for c in ['ER_proxy','PR_proxy','HER2_proxy','HR_proxy']: assert r[c].isin([0,1]).all()
 assert (r.HR_proxy==(r.ER_proxy|r.PR_proxy)).all()
 rules=pd.DataFrame([{'drug':d,'rule':v,'source':SOURCES[v],'source_checked':'2026-12-24'} for d,v in RULES.items()]); rules.to_csv(out/'drug_rules.csv',index=False)
 x=r.merge(rules[['drug','rule']],how='cross'); x['compatibility_label']=np.select([x.rule.eq('HR'),x.rule.eq('HER2'),x.rule.eq('HR_HER2low')],[x.HR_proxy,x.HER2_proxy,x.HR_proxy*(1-x.HER2_proxy)],default=-1).astype('int8'); x['shared_reference_label']=1; x['compatibility_status']=x.compatibility_label.map({1:'proxy_match',0:'proxy_mismatch',-1:'unknown'}); assert len(x)==len(r)*17
 x.to_csv(out/'fold_labels.csv.gz',index=False,compression={'method':'gzip','mtime':0}); t=x.loc[x.inner_patient.eq('') & x.role.eq('test')]; assert len(t)==43*17; t.to_csv(out/'outer_test_labels.csv',index=False); s=t.groupby('patient_id').compatibility_label.value_counts().unstack(fill_value=0).reindex(columns=[1,0,-1],fill_value=0); s.columns=['matches','mismatches','unknown']; s.to_csv(out/'outer_patient_counts.csv'); info={'command':[sys.executable,*sys.argv],'input_sha256':{k:hashlib.sha256(Path(getattr(a,k)).read_bytes()).hexdigest() for k in ['proxies','reference']},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'versions':{'pandas':pd.__version__,'numpy':np.__version__},'rows':len(x),'outer_counts':t.compatibility_status.value_counts().to_dict(),'outer_patients_without_match':int(s.matches.eq(0).sum()),'limitation':'Receptor proxy agreement only; not clinical eligibility or response. Unknown (-1) and unlisted drugs excluded from compatibility AUROC. Rule baseline is tautological; no independent validation implied.'}; (out/'run_info.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info,indent=2))
if __name__=='__main__': main()
