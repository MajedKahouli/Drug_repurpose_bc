"""JBHI-03838-2026 | Development-only fixed-weight sensitivity, Step 10c.
Run from project root. No external inputs, model fit, or weight selection.
Reads only verified 09e development arrays/metrics and frozen 07e predictions.
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path("major_revision")
DEV = ROOT / "09_external/05_development_evaluation"
RANK = ROOT / "03_results/pooled_ranking_evaluation"
OUT = ROOT / "10_consolidation/02_weight_sensitivity"
DEV_SHA = "3b453e2baf35ba0e182ca6951aff4915b808d03216c2a837deae6489e1f4785a"
RANK_SHA = "a0e3debaf001d22aa969eeddee3c2587d4792299985b73e17b95e142a2e8d3bf"
METRICS_SHA = "8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239"
SCORER_SHA = "731cac2b1832547ca1854342827b99867e2980cc3834e75d858ad3e9e4e20a03"
BASE = (60, 20, 20)
# Fixed before this analysis: reproduce the neighborhood stated in the original manuscript.
GRID = [(r,p,100-r-p) for r in range(50,71,5) for p in range(10,31,5)]
BRANCHES = ("log_individual", "linear_individual")
ENDPOINTS = ("shared_all", "shared_mapped", "compat")
FIELDS = ("auc","ap","hit10","hit25","hit50","tie_expected_hit10",
          "tie_expected_hit25","tie_expected_hit50","first_positive_rank")
POLICY = {
    "primary": "Log individual fixed-prior sensitivity on the 43 development pairs.",
    "secondary": "Matched linear individual branch as a scale sensitivity; same grid.",
    "grid": "Reversal 0.50 to 0.70, proximity 0.10 to 0.30, both by 0.05; overlap = 1 - r - p. Includes the zero-overlap boundary.",
    "original_weights": [0.6,0.2,0.2],
    "normalization": "Exact 09e population z-score policy and proximity polarity; mapped evaluation subsets the full-universe score.",
    "endpoints": "Shared approval recovery (17/10755 and 16/884); expression-proxy compatibility among 10 drugs (28/43 two-class patients). No observed treatment response.",
    "selection": "Exploratory sensitivity only, grid declared before computing these results but after previous development/external evaluations. All 25 configurations reported. No weights selected, no refit, no external scores or labels read; locked 09g remains unchanged.",
    "inference": "Descriptive paired differences and Top-25 list overlap only; no hypothesis tests or multiplicity-based selection.",
}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def load_script(path, digest, name):
    require(sha(path)==digest, f"Verified script hash mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def score(z, weights):
    r,p,o=(x/100 for x in weights)
    return r*z[0]+p*z[1]+o*z[2]

def top25(s, names):
    return set(names[np.lexsort((names,-s))[:25]])

def compare_metrics(new, old, context):
    require(int(new["n_candidates"])==int(old["n_candidates"]) and
            int(new["n_positives"])==int(old["n_positives"]),f"Label counts differ: {context}")
    for field in FIELDS:
        if field in new:
            require(np.isclose(new[field],old[field],rtol=0,atol=1e-12,equal_nan=True),
                    f"Metric parity failed {context}/{field}: {new[field]} != {old[field]}")

def summarize(df):
    keys=["branch","endpoint","wr","wp","wo","is_original"]
    return df.groupby(keys,sort=True,dropna=False).agg(
        n_patients=("patient","size"), n_evaluable=("auc","count"),
        median_auc=("auc","median"),mean_auc=("auc","mean"),
        mean_ap=("ap","mean"),hit10=("hit10","mean"),hit25=("hit25","mean"),
        hit50=("hit50","mean"),tie_expected_hit25=("tie_expected_hit25","mean"),
        mean_delta_auc=("delta_auc_vs_original","mean"),
        median_delta_auc=("delta_auc_vs_original","median"),
        mean_delta_hit25=("delta_hit25_vs_original","mean"),
        mean_top25_overlap=("top25_overlap_count","mean"),
        min_top25_overlap=("top25_overlap_count","min")).reset_index()

def evaluate_patient(met, pid, branch, z, names, endpoints, old, baseline):
    rows=[]
    b=score(z,BASE)
    require(np.allclose(b,baseline,rtol=0,atol=1e-12),f"Frozen score parity failed: {pid}/{branch}")
    max_error=float(np.max(np.abs(b-baseline)))
    for endpoint,ix,y,top in endpoints:
        m0=met.metrics(y,b[ix],names[ix],top)
        compare_metrics(m0,old.loc[(pid,endpoint,branch+"_prior")],f"{pid}/{branch}/{endpoint}")
        t0=top25(b[ix],names[ix]) if top else set()
        for w in GRID:
            ss=score(z,w)[ix]
            m=met.metrics(y,ss,names[ix],top)
            rows.append(dict(patient=pid,branch=branch,endpoint=endpoint,
                             wr=w[0]/100,wp=w[1]/100,wo=w[2]/100,is_original=w==BASE,
                             **m,delta_auc_vs_original=m["auc"]-m0["auc"],
                             delta_hit25_vs_original=m["hit25"]-m0["hit25"] if top else np.nan,
                             top25_overlap_count=len(t0 & top25(ss,names[ix])) if top else np.nan))
    return rows,max_error

def self_test(met, dev):
    met.self_test()
    require(len(GRID)==25 and len(set(GRID))==25 and BASE in GRID and
            all(sum(w)==100 and min(w)>=0 for w in GRID),"Grid definition failed")
    r=np.linspace(-1,1,55);p=np.r_[np.nan,np.arange(54.)];o=np.r_[np.ones(12),np.zeros(43)]
    z=np.stack([dev.zscore(r),dev.zscore(-p),dev.zscore(o)])
    b=dev.prior(r,p,o)
    require(np.array_equal(score(z,BASE),b) and z[1,0]==0,"Baseline/missing proximity parity failed")
    names=np.array([f"d{i:02d}" for i in range(55)])
    y=np.zeros(55,int);y[[0,20,54]]=1
    ix=np.arange(55);mi=np.arange(1,55);ci=np.arange(10)
    ep=[("shared_all",ix,y,True),("shared_mapped",mi,y[mi],True),
        ("compat",ci,y[ci],False)]
    old=pd.DataFrame([dict(patient="T",endpoint=e,method="log_individual_prior",
                          **met.metrics(yy,b[ii],names[ii],t)) for e,ii,yy,t in ep]).set_index(["patient","endpoint","method"])
    rows,err=evaluate_patient(met,"T","log_individual",z,names,ep,old,b)
    d=pd.DataFrame(rows);s=summarize(d)
    require(len(rows)==75 and len(s)==75 and err==0,"Synthetic sensitivity output size failed")
    original=d[d.is_original]
    require((original.delta_auc_vs_original==0).all() and
            (original.top25_overlap_count.dropna()==25).all(),"Original weight check failed")
    require(d[d.endpoint=="compat"].hit25.isna().all(),"Compatibility Top-k prohibited")
    print("SELF-TEST PASS — 25 fixed weights, exact baseline polarity, missingness, three endpoints, paired differences and Top-25 overlap",flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev",type=Path,default=DEV)
    ap.add_argument("--ranking",type=Path,default=RANK)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--metrics",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    ap.add_argument("--scorer",type=Path,default=Path(__file__).with_name("09e_harmonized_development.py"))
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    met=load_script(a.metrics,METRICS_SHA,"weight_sensitivity_metrics")
    dev=load_script(a.scorer,SCORER_SHA,"weight_sensitivity_scorer")
    self_test(met,dev)
    if a.self_test:return
    start=time.time()
    require(not a.out.exists() or (a.out.is_dir() and not any(a.out.iterdir())),
            "Output directory is not empty; use a fresh --out. No overwrite.")
    inputs={}
    def pin(path,digest):
        actual=sha(path);require(actual==digest,f"Input SHA256 mismatch: {path}");inputs[str(path)]=actual
    pin(a.metrics,METRICS_SHA);pin(a.scorer,SCORER_SHA)
    pin(a.dev/"run_info.json",DEV_SHA);pin(a.ranking/"run_info.json",RANK_SHA)
    dr=read_json(a.dev/"run_info.json");rr=read_json(a.ranking/"run_info.json")
    require(dr["status"]=="PASS_DEVELOPMENT_ONLY" and dr["n_patients"]==43 and
        dr["n_profiles"]==130 and dr["n_candidates"]==10755 and dr["n_scored_mapped"]==884 and
        dr["n_null"]==1000,"09e full development run required")
    require(rr["status"]=="PASS" and rr["n_patients"]==43 and rr["n_compat_evaluable"]==28,"07e full run required")
    for n in ("features.npz","fixed_prior_scores.npz","per_patient.csv","summary.csv","frozen_reference_drugs.json","scoring_policy.json"):
        pin(a.dev/n,dr["output_sha256"][n])
    refs=read_json(a.dev/"frozen_reference_drugs.json")
    with np.load(a.dev/"features.npz",allow_pickle=False) as f:
        names=f["drugs"].astype(str);profiles=f["profiles"].astype(str);scopes=f["scopes"].astype(str)
        R=f["reversal"];P=f["prox_z"];O=f["jaccard"];mapped=f["mapped"]
    require(len(profiles)==len(set(profiles))==130 and len(scopes)==130 and
            np.array_equal(names,np.unique(names)) and len(names)==10755 and
            mapped.shape==(10755,) and mapped.dtype==bool and mapped.sum()==884 and
            all(x.shape==(130,10755) for x in [R,P,O]),"Frozen axes/shape mismatch")
    require(np.isfinite(R).all() and np.isfinite(O).all() and (np.abs(R)<=1+1e-10).all()
            and (O>=0).all() and (O<=1).all() and
            np.array_equal(np.isfinite(P),np.broadcast_to(mapped,P.shape)) and
            np.isnan(P[:,~mapped]).all(),"Invalid frozen feature coverage")
    with np.load(a.dev/"fixed_prior_scores.npz",allow_pickle=False) as f:
        require(np.array_equal(f["profiles"],profiles) and np.array_equal(f["drugs"],names) and
                np.array_equal(f["mapped"],mapped) and np.array_equal(f["weights"],[.6,.2,.2]),
                "Fixed score axes/weights mismatch")
        S=f["prior"]
    require(S.shape==R.shape and np.isfinite(S).all(),"Invalid original score array")
    loc={k:i for i,k in enumerate(profiles)}
    ids=sorted(k.split("__")[0] for k,sc in zip(profiles,scopes) if sc=="log_individual")
    require(len(ids)==len(set(ids))==43 and all(pid+"__"+b in loc and scopes[loc[pid+"__"+b]]==b
            for b in BRANCHES for pid in ids),"Development patient/profile mismatch")
    old=pd.read_csv(a.dev/"per_patient.csv").set_index(["patient","endpoint","method"],verify_integrity=True)
    require(set(old.index.get_level_values("patient"))==set(ids),"Archived metrics patient set mismatch")
    rank_hash={k.replace(chr(92),"/"):v for k,v in rr["output_sha256"].items()}
    all_ix=np.arange(len(names));mapped_ix=np.flatnonzero(mapped)
    rows=[];checks=[];n_compat=0
    for n,pid in enumerate(ids,1):
        pred={}
        for mode in ("shared","compat"):
            rel=f"predictions/{mode}_{pid}.parquet"
            path=a.ranking/rel;pin(path,rank_hash[rel])
            pred[mode]=pd.read_parquet(path).sort_values("drug").reset_index(drop=True)
        sh,co=pred["shared"],pred["compat"]
        require(np.array_equal(sh.drug.to_numpy(),names) and
                np.array_equal(sh.ppi_mapped.to_numpy(),mapped),"Approval axis mismatch")
        y=sh.label.to_numpy(int);cy=co.label.to_numpy(int)
        ix=pd.Index(names).get_indexer(co.drug)
        require(set(sh.label)=={0,1} and y.sum()==17 and y[mapped].sum()==16 and
                set(names[y==1])==set(refs["shared"]) and len(co)==10 and co.drug.is_unique and
                set(co.label)<={0,1} and (ix>=0).all() and set(co.drug)==set(refs["compatibility_drugs"]),
                f"Frozen reference labels mismatch: {pid}")
        n_compat+=int(0<cy.sum()<len(cy))
        endpoints=[("shared_all",all_ix,y,True),("shared_mapped",mapped_ix,y[mapped],True),
                   ("compat",ix,cy,False)]
        for b in BRANCHES:
            i=loc[pid+"__"+b]
            z=np.stack([dev.zscore(R[i]),dev.zscore(-P[i]),dev.zscore(O[i])])
            require(np.isfinite(z).all() and (z[1,~mapped]==0).all(),"Invalid normalized features")
            rec,err=evaluate_patient(met,pid,b,z,names,endpoints,old,S[i])
            rows.extend(rec);checks.append(dict(patient=pid,branch=b,max_original_score_error=err,
                shared_positives=int(y.sum()),mapped_positives=int(y[mapped].sum()),
                compat_positives=int(cy.sum()),compat_evaluable=0<cy.sum()<len(cy)))
        if n%5==0 or n==len(ids):print(f"Verified and evaluated {n}/{len(ids)} development patients",flush=True)
    require(n_compat==28,"Unexpected evaluable proxy patients")
    df=pd.DataFrame(rows);summary=summarize(df)
    require(len(df)==43*2*25*3 and len(summary)==2*25*3 and
            (summary.n_patients==43).all() and
            (summary.n_evaluable==np.where(summary.endpoint=="compat",28,43)).all(),
            "Grid or metric coverage incomplete")
    oldsum=pd.read_csv(a.dev/"summary.csv").set_index(["endpoint","method"],verify_integrity=True)
    for _,row in summary[summary.is_original].iterrows():
        ref=oldsum.loc[(row.endpoint,row.branch+"_prior")]
        for field in ("n_evaluable","median_auc","mean_auc","mean_ap","hit10","hit25","hit50","tie_expected_hit25"):
            require(np.isclose(row[field],ref[field],rtol=0,atol=1e-12,equal_nan=True),
                    f"Cohort summary parity failed {row.branch}/{row.endpoint}/{field}")
    ranges=[]
    for (branch,end),g in summary.groupby(["branch","endpoint"]):
        base=g.loc[g.is_original].iloc[0];alts=g.loc[~g.is_original]
        ranges.append(dict(branch=branch,endpoint=end,n_grid=len(g),
            original_median_auc=base.median_auc,min_median_auc=g.median_auc.min(),
            max_median_auc=g.median_auc.max(),
            original_mean_auc=base.mean_auc,min_mean_auc=g.mean_auc.min(),max_mean_auc=g.mean_auc.max(),
            original_hit25=base.hit25,min_hit25=g.hit25.min(),max_hit25=g.hit25.max(),
            min_mean_top25_overlap=alts.mean_top25_overlap.min(),
            max_mean_top25_overlap=alts.mean_top25_overlap.max()))
    ranges=pd.DataFrame(ranges)
    a.out.mkdir(parents=True,exist_ok=True)
    for file,table in [("per_patient.csv",df),("summary.csv",summary),("range_summary.csv",ranges),
                       ("baseline_parity.csv",pd.DataFrame(checks))]:
        table.to_csv(a.out/file,index=False)
    (a.out/"policy.json").write_text(json.dumps(POLICY,indent=2)+"\n",encoding="utf-8")
    info=dict(status="PASS_DEVELOPMENT_WEIGHT_SENSITIVITY",n_patients=43,n_compat_evaluable=28,
        n_grid=25,n_branches=2,n_rows=len(df),original_weights=[.6,.2,.2],
        max_original_score_error=max(x["max_original_score_error"] for x in checks),
        policy=POLICY,script_sha256=sha(Path(__file__)),input_sha256=inputs,
        output_sha256={p.name:sha(p) for p in sorted(a.out.iterdir()) if p.is_file()},
        command=sys.argv,elapsed_seconds=time.time()-start,versions=dict(python=platform.python_version(),
            numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (a.out/"run_info.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(ranges.to_string(index=False),flush=True)
    print(f"CHECKS PASSED — {len(df)} patient-grid endpoint rows; all original-weight metrics match 09e; no external evaluation or weight selection",flush=True)

if __name__=="__main__":
    main()
