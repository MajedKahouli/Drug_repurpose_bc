import argparse,json
import numpy as np
import pandas as pd
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--candidate',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=pd.read_csv(a.reference);c=pd.read_csv(a.candidate);assert r.drug.is_unique and c.drug.is_unique and set(r.drug)==set(c.drug);m=r.merge(c,on='drug',suffixes=('_ref','_new'));report={}
for col in ['new_raw','new_z','null_mean','null_sd','n_null','module_lcc','targets_lcc']:
    x=m[col+'_ref'].to_numpy();y=m[col+'_new'].to_numpy();report[col]={'max_abs_difference':float(np.max(np.abs(x-y))),'pass':bool(np.allclose(x,y,rtol=1e-10,atol=1e-10))}
report['pass']=all(v['pass'] for v in report.values());Path(a.out).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));raise SystemExit(0 if report['pass'] else 1)
