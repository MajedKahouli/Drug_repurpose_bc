"""JBHI 09g: evaluate the already frozen external scores, no fitting or tuning.
Run from the project root. All score files and labels must match prior receipts.
All endpoints are reference/receptor concordance, not observed treatment response.
"""
import argparse, hashlib, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, hypergeom, spearmanr
import scipy, sklearn

ROOT=Path("major_revision")
EXT=ROOT/"09_external"
SCORE_SHA="1b4165ef3d61b396547a6f74e04a41ef6e1f9a2ddaca5014820b05d4be014dd8"
CONFIG_SHA="d888c5d0bfaebe17fd6969869fd63bd1b5bb212e6a3f4922852eba188675c1fa"
DEV_SHA="3b453e2baf35ba0e182ca6951aff4915b808d03216c2a837deae6489e1f4785a"
HARM_SHA="b97bda362fd02e8aff249f43c43cb7904a0425bc9a62bd506e69ba0d07d284e3"
ELIG_SHA="d1917f09daa79f22095a564a51d6c0bee93ca46c3955d7dde35f75cab2b719d6"
PAIRS_SHA="70c4bce3ba8d37aab824d7a9503d7589a814c7779de74932e4b0add8cfd4f4b9"
RULE_SHA="e039e24366ba223e8bdaa390804ad02d98bc8e1b659c2a10de52847be83d39ef"
MET_SHA="8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239"
STEP_SHA="731cac2b1832547ca1854342827b99867e2980cc3834e75d858ad3e9e4e20a03"
SCORER_SHA="85ca4644aaee429ae418c198b2543112869b0635ed772574b8f8cb102085b4bf"
EXPECTED={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109}
METHODS=("log_individual_prior","frozen_dev_pool_prior","coverage_matched_pool_prior","log_reversal_only","log_proximity_only","log_overlap_only","log_no_proximity","target_count","target_availability")
ENDPOINTS=("shared_all","shared_mapped","recorded_receptor_compat","recorded_er_proxy_compat")
PRIMARY="log_individual_prior"
POLICY={
 "freeze":"Evaluate the exact 09f score bytes. No fitting, weights, normalization changes or endpoint selection based on outcomes.",
 "approval":"17 frozen approval labels among 10755 candidates, 16 among 884 LCC-mapped candidates. Unlisted drugs are unlabeled operational negatives, not known ineffective therapies. Mapped scores are subsets of full-universe scores, not renormalized.",
 "recorded_receptor_compat":"Reuse the 10 frozen receptor rules. HR positive if recorded ER or PR positive; HR negative only if both negative; else unknown. HER2 uses recorded status (TCGA IHC only); unknown/equivocal stays unknown. HR/HER2-negative conjunction is false if any necessary condition is definitely false, true if both known true, otherwise unknown. Other seven approved drugs and unlisted drugs are excluded, not negatives. Only patients with both known compatible and incompatible labels contribute AUROC/AP. No Top-k on 10-drug endpoint.",
 "recorded_er_proxy_compat":"Sensitivity only: substitute recorded ER for HR, with unknown retained. This is an ER-based proxy for HR-dependent rules, not complete clinical HR, particularly where GEO PR is unreported.",
 "comparators":"Frozen 43-donor prior, coverage-matched donor prior (mask only), isolated R/P/O, .75 R + .25 O without proximity, target count and target availability. All scores follow 09e and 09f.",
 "samples":"All 303 pairs primary, cohort-specific and pooled descriptive results. Repeat after removing 12 preflagged GEO B-suffix pairs (291 remaining), regardless of outcomes; never discard based on score.",
 "metrics":"Per-patient AUROC/AP, deterministic alphabetical Top-10/25/50 and tie-expected any-hit, plus first positive rank. Single-class or all-unknown compatibility observations remain in denominators and coverage counts but metrics undefined. Pooled summaries are patient-weighted, not cohort-weighted.",
 "comparisons":"Paired AUROC differences and win/loss/tie counts. Exploratory Wilcoxon tests and Holm adjustment across all primary-cohort-set endpoint/control comparisons (pooled and each cohort); no p-values for B-excluded sensitivity. Dependence of shared approvals and repeated drug-level labels limits inference; no clinical response claims.",
 "within_drug":"Exploratory across-patient discrimination for each of 10 receptor-rule drugs, within each cohort, on tie-averaged full-universe score percentile. Exclude unknown label; AUROC/AP undefined if either class absent. Separates patient-context ranking changes from drug-level constant propensities. No hypothesis tests across drugs; no pooling across platforms.",
 "limitations":"Recorded receptor rules are partial biological concordance, not treatment eligibility, which also depends on stage, prior treatment, BRCA/PIK3CA and other criteria. Assay details and treatment timing are incomplete. TCGA HER2 IHC is not full adjudication. Neither endpoint establishes individual drug response."
}
def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(p.read_text(encoding="utf-8"))
def load(p,h,name):
    req(sha(p)==h,f"Script hash mismatch: {p}")
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def read(p,sep=","):return pd.read_csv(p,sep=sep,dtype=str,keep_default_na=False)
def hr(er,pr):
    return "positive" if "positive" in (er,pr) else "negative" if er==pr=="negative" else "unknown"
def label(rule,h,b):
    inv={"positive":"negative","negative":"positive","unknown":"unknown"}
    vals=[h] if rule=="HR" else [b] if rule=="HER2" else [h,inv[b]] if rule=="HR_HER2low" else []
    return 0 if "negative" in vals else 1 if vals and all(v=="positive" for v in vals) else -1
def score_methods(step,r,p,o,s,fixed,matched,count,mapped,qc=True):
    calc=step.prior(r,p,o)
    req(np.allclose(calc,s,rtol=0,atol=2e-12),"Frozen score formula differs")
    scores=(s,fixed,matched,r,step.zscore(-p),o,.75*step.zscore(r)+.25*step.zscore(o),count.astype(float),mapped.astype(float))
    req(all(np.isfinite(a).all() for a in scores),"Nonfinite method score")
    return dict(zip(METHODS,scores))
def self_test(step,met):
    met.self_test()
    req(hr("negative","unknown")=="unknown" and hr("negative","positive")=="positive" and hr("negative","negative")=="negative","HR rule test")
    req(label("HR","unknown","positive")==-1 and label("HER2","unknown","negative")==0 and label("HR_HER2low","positive","negative")==1,"Rule test")
    req(label("HR_HER2low","unknown","positive")==0 and label("HR_HER2low","positive","unknown")==-1,"Conjunction test")
    n=np.array(["a","b","c"]); r=np.array([.1,.2,.3]); p=np.array([np.nan,1.,-1.]); o=np.array([0.,0.,.2]); s=step.prior(r,p,o)
    d=score_methods(step,r,p,o,s,s,s,np.array([0,1,2]),np.array([False,True,True]))
    req(np.array_equal(d[PRIMARY],s) and d["log_proximity_only"][0]==0 and d["log_proximity_only"][2]>d["log_proximity_only"][1],"Score test")
    req(np.array_equal(rankdata(np.ones(3),method="average"),[2.,2.,2.]),"Rank tie test")
    print("SELF-TEST PASS — receptor unknown propagation, conjunctions, frozen score parity, tie policy",flush=True)
def median_or_nan(x):
    return x.dropna().median() if x.notna().any() else np.nan
def summarize(df):
    rows=[]
    for (cohort,end,m),g in df.groupby(["cohort","endpoint","method"],sort=True):
        rows.append(dict(cohort=cohort,endpoint=end,method=m,n_patients=len(g),n_evaluable=int(g.auc.notna().sum()),
            n_single_class_or_unknown=int(g.auc.isna().sum()),median_auc=median_or_nan(g.auc),mean_auc=g.auc.mean(),mean_ap=g.ap.mean(),
            hit10=g.hit10.mean(),hit25=g.hit25.mean(),hit50=g.hit50.mean(),tie_expected_hit10=g.tie_expected_hit10.mean(),
            tie_expected_hit25=g.tie_expected_hit25.mean(),tie_expected_hit50=g.tie_expected_hit50.mean(),median_first_positive_rank=median_or_nan(g.first_positive_rank),
            mean_known_labels=g.n_candidates.mean(),mean_positives=g.n_positives.mean()))
    return pd.DataFrame(rows)
def compare(df,met,tests):
    rows=[]
    for (cohort,end),g in df.groupby(["cohort","endpoint"],sort=True):
        piv=g.pivot(index="patient_key",columns="method",values="auc")
        hp=g.pivot(index="patient_key",columns="method",values="hit25")
        for control in METHODS[1:]:
            d=(piv[PRIMARY]-piv[control]).dropna().to_numpy(float);h=(hp[PRIMARY]-hp[control]).dropna().to_numpy(float)
            rows.append(dict(cohort=cohort,endpoint=end,control=control,n_evaluable=len(d),mean_delta_auc=np.mean(d) if len(d) else np.nan,
                median_delta_auc=np.median(d) if len(d) else np.nan,wins=int((d>1e-12).sum()),losses=int((d<-1e-12).sum()),
                ties=int((np.abs(d)<=1e-12).sum()),nominal_p=(float(wilcoxon(d).pvalue) if np.any(d!=0) else 1.) if tests and len(d) else np.nan,
                top25_mean_delta=np.mean(h) if len(h) else np.nan,top25_individual_only=int((h==1).sum()) if len(h) else np.nan,
                top25_control_only=int((h==-1).sum()) if len(h) else np.nan))
    out=pd.DataFrame(rows);out["holm_p_exploratory"]=met.holm(out.nominal_p if tests else np.full(len(out),np.nan))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",type=Path,default=EXT/"06_external_ranking")
    p.add_argument("--development",type=Path,default=EXT/"05_development_evaluation")
    p.add_argument("--harm",type=Path,default=EXT/"04_harmonized_signatures")
    p.add_argument("--eligibility",type=Path,default=EXT/"02_eligibility_final")
    p.add_argument("--rules",type=Path,default=ROOT/"03_results/clinical_labels/drug_rules.csv")
    p.add_argument("--metrics",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    p.add_argument("--step09e",type=Path,default=Path(__file__).with_name("09e_harmonized_development.py"))
    p.add_argument("--out",type=Path,default=EXT/"07_external_evaluation")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--check-only",action="store_true",help="Verify score files, axes and label coverage; no performance output.")
    a=p.parse_args(); t0=time.time(); step=load(a.step09e,STEP_SHA,"dev09e"); met=load(a.metrics,MET_SHA,"metrics07e"); self_test(step,met)
    if a.self_test:return
    req(a.check_only or not a.out.exists(),"Output directory exists; use a fresh --out, do not overwrite")
    inputs={}
    def pin(path,digest):
        h=sha(path);req(h==digest,f"Frozen input hash mismatch: {path}");inputs[str(path)]=h
    for path,h in [(a.step09e,STEP_SHA),(a.metrics,MET_SHA),(a.scores/"run_info.json",SCORE_SHA),(a.development/"run_info.json",DEV_SHA),(a.harm/"run_info.json",HARM_SHA),(a.eligibility/"run_info.json",ELIG_SHA),(a.rules,RULE_SHA)]:
        pin(path,h)
    sr=js(a.scores/"run_info.json");dev=js(a.development/"run_info.json");harm=js(a.harm/"run_info.json");elig=js(a.eligibility/"run_info.json")
    req(sr["status"]=="PASS_EXTERNAL_SCORE_ONLY" and sr["n_patients"]==303 and sr["n_profiles"]==606 and sr["cohort_counts"]==EXPECTED and sr["n_candidates"]==10755 and sr["n_scored_mapped"]==884 and sr["n_null"]==1000 and sr["n_batches"]==5 and sr["max_direct_null_difference"]<1e-12 and sr["script_sha256"]==SCORER_SHA and sr["config_sha256"]==CONFIG_SHA,"Wrong scoring receipt")
    req(sr["development_receipt_sha256"]==DEV_SHA and sr["harmonization_receipt_sha256"]==HARM_SHA and harm["eligibility_receipt_sha256"]==ELIG_SHA,"Provenance chain mismatch")
    for n,h in sr["output_sha256"].items():pin(a.scores/n,h)
    pin(a.scores/"scoring_config.json",CONFIG_SHA); conf=js(a.scores/"scoring_config.json")
    req(not conf["pilot"] and conf["n_null"]==1000 and conf["seed"]==sr["seed"] and conf["development_policy"]==step.POLICY and conf["policy"]==sr["policy"],"Scoring configuration mismatch")
    pin(a.development/"frozen_reference_drugs.json",dev["output_sha256"]["frozen_reference_drugs.json"])
    pin(a.development/"fixed_prior_scores.npz",dev["output_sha256"]["fixed_prior_scores.npz"])
    req(elig["output_sha256"]["eligible_pairs.tsv"]==PAIRS_SHA,"Eligibility table changed")
    pin(a.eligibility/"eligible_pairs.tsv",PAIRS_SHA);pairs=read(a.eligibility/"eligible_pairs.tsv","\t")
    req(pairs.groupby("cohort").size().to_dict()==EXPECTED and not pairs.duplicated(["cohort","patient_id"]).any() and pairs.tumor_sample.is_unique and pairs.normal_sample.is_unique and set(pairs.status)=={"eligible_metadata"},"Eligible axes invalid")
    req(not (set(pairs.tumor_sample)&set(pairs.normal_sample)),"Overlapping tumor-normal samples")
    for col in ["er","pr","her2"]:req(set(pairs[col])<={"positive","negative","unknown"},"Unexpected receptor status")
    pairs["exclude_B"]=pairs["flags"].str.contains("exclude_in_sensitivity",regex=False)
    req(pairs.exclude_B.sum()==12 and set(pairs.loc[pairs.exclude_B,"cohort"])=={"GSE70905"},"Unexpected B-suffix exclusions")
    pairs["patient_key"]=pairs.cohort+"__"+pairs.patient_id;pairs=pairs.set_index("patient_key",drop=False)
    refs=js(a.development/"frozen_reference_drugs.json");rules=read(a.rules);req(rules.drug.is_unique,"Duplicate drug rules")
    rules=rules.set_index("drug").rule.to_dict();shared=sorted(refs["shared"]);compat=sorted(refs["compatibility_drugs"])
    req(len(shared)==17 and len(compat)==10 and set(compat)=={x for x,r in rules.items() if r in ("HR","HER2","HR_HER2low")} and set(shared)==set(rules),"Reference rules mismatch")
    f=js(a.scores/"frozen_control.json");req(f["config_sha256"]==CONFIG_SHA and f["sha256"]==sr["output_sha256"]["frozen_control.npz"],"Frozen control receipt mismatch")
    with np.load(a.scores/"frozen_control.npz",allow_pickle=False) as z:
        names=z["drugs"].astype(str);mapped=z["mapped"];count=z["target_count"];fixed=z["prior"]
        req(np.allclose(step.prior(z["reversal"],z["prox_z"],z["jaccard"]),fixed,rtol=0,atol=2e-12),"Fixed control formula mismatch")
    req(len(names)==len(set(names))==10755 and np.array_equal(names,np.unique(names)) and mapped.dtype==np.bool_ and mapped.sum()==884 and count.shape==mapped.shape and (count>=0).all() and np.all(count[mapped]>0),"Candidate axis invalid")
    with np.load(a.development/"fixed_prior_scores.npz",allow_pickle=False) as z:
        j=np.flatnonzero(z["profiles"]=="FROZEN_DEV_POOL")
        req(len(j)==1 and np.array_equal(z["drugs"],names) and np.array_equal(z["mapped"],mapped) and np.array_equal(z["prior"][j[0]],fixed),"Frozen control not identical to 09e")
    y=np.isin(names,shared).astype(int);ix=pd.Index(names).get_indexer(compat)
    req(y.sum()==17 and y[mapped].sum()==16 and (ix>=0).all(),"Reference mapping differs")
    req(set(conf["selected_drugs"])==set(names[mapped]) and len(conf["selected_drugs"])==884,"Mapped candidate list mismatch")
    labels=[];by_key={}
    for k,r in pairs.iterrows():
        H=hr(r.er,r.pr);L={}
        for end,h in [("recorded_receptor_compat",H),("recorded_er_proxy_compat",r.er)]:
            ll=np.array([label(rules[d],h,r.her2) for d in compat],int);L[end]=ll
            for d,v in zip(compat,ll):labels.append(dict(patient_key=k,cohort=r.cohort,patient_id=r.patient_id,endpoint=end,drug=d,rule=rules[d],er=r.er,pr=r.pr,her2=r.her2,hr=H,label=int(v),exclude_B=r.exclude_B))
        by_key[k]=L
    lab=pd.DataFrame(labels)
    audit=lab.groupby(["cohort","endpoint","label"]).size().rename("n_pairs").reset_index()
    evaluated=lab.groupby(["cohort","endpoint","patient_key"]).label.agg(lambda x: 0 in set(x) and 1 in set(x)).rename("evaluable").reset_index()
    n_eval=evaluated.groupby(["cohort","endpoint"]).evaluable.sum()
    req(n_eval.xs("recorded_receptor_compat",level="endpoint").to_dict()=={"GSE70905":37,"GSE70947":106,"TCGA-BRCA":64},"Recorded receptor coverage differs")
    print("Recorded receptor compatibility: 207/303 patients have both known classes; unknown labels excluded.",flush=True)
    manifest=pd.read_csv(a.scores/"batch_manifest.csv");q=pd.read_csv(a.scores/"profile_checks.csv",dtype={"patient_id":str})
    req(len(manifest)==5 and manifest.batch.tolist()==list(range(1,6)) and len(q)==606 and q.profile.is_unique,"Batch manifest invalid")
    qr=q.set_index("profile");keys=[];rows=[];drug_rows=[];similarity=[]
    for b in manifest.itertuples(index=False):
        rec=js(a.scores/b.receipt); group=conf["batches"][b.batch-1]
        expect=[f"{c}__{i}__{s}" for c,i in group for s in ("individual","coverage_matched_pool")]
        req(rec["status"]=="PASS_BATCH" and rec["profiles"]==expect and rec["config_sha256"]==CONFIG_SHA and rec["sha256"]==b.sha256==sr["output_sha256"][b.file] and b.receipt_sha256==sr["output_sha256"][b.receipt] and rec["n_profiles"]==2*b.n_pairs==len(expect) and rec["max_direct_null_difference"]<1e-12,"Batch certificate mismatch")
        with np.load(a.scores/b.file,allow_pickle=False) as z:
            req(np.array_equal(z["profiles"],expect) and np.array_equal(z["drugs"],names) and np.array_equal(z["mapped"],mapped) and np.array_equal(z["target_count"],count),"Batch axes changed")
            R=z["reversal"];P=z["prox_z"];O=z["jaccard"];S=z["prior"];raw=z["prox_raw"];sel=z["null_drug_indices"];mu=z["null_mean"];sd=z["null_sd"]
            shape=(len(expect),len(names))
            req(all(x.shape==shape for x in (R,P,O,S,raw)) and np.array_equal(np.sort(sel),np.flatnonzero(mapped)) and mu.shape==sd.shape==(len(expect),884) and np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all(),"Score dimensions invalid")
            req(np.isfinite(R).all() and np.max(np.abs(R))<=1+1e-10 and np.isfinite(O).all() and (O>=0).all() and (O<=1).all() and np.array_equal(np.isfinite(P),np.broadcast_to(mapped,shape)) and np.array_equal(np.isfinite(raw),np.broadcast_to(mapped,shape)) and np.allclose(P[:,sel],(raw[:,sel]-mu)/sd,rtol=0,atol=2e-12),"Feature/null parity failed")
            for j in range(len(expect)):req(np.allclose(step.prior(R[j],P[j],O[j]),S[j],rtol=0,atol=2e-12),"Frozen prior differs")
            req(np.array_equal(z["cohorts"],[c for c,i in group for _ in range(2)]) and np.array_equal(z["patient_ids"],[i for c,i in group for _ in range(2)]) and np.array_equal(z["scopes"],np.tile(["individual","coverage_matched_pool"],len(group))),"Batch profile metadata changed")
            for k,(c,i) in enumerate(group):
                key=c+"__"+i;req(key in pairs.index and key not in keys,"Batch patient missing or duplicate");keys.append(key)
                j=2*k; qa=qr.loc[expect[j]];qb=qr.loc[expect[j+1]]
                req(qa.n_common_lincs==qb.n_common_lincs and qa.n_measured_original==qb.n_measured_original and qa.n_module==qb.n_module==300 and qa.n_source_patients==1 and qb.n_source_patients==43,"Profile coverage/control mismatch")
                if a.check_only:continue
                sc=score_methods(step,R[j],P[j],O[j],S[j],fixed,S[j+1],count,mapped)
                common=dict(cohort=c,patient_id=i,patient_key=key,exclude_B=bool(pairs.loc[key,"exclude_B"]))
                for end in ENDPOINTS:
                    if end=="shared_all":jj=np.arange(len(names));yy=y
                    elif end=="shared_mapped":jj=np.flatnonzero(mapped);yy=y[jj]
                    else:
                        ll=by_key[key][end];jj=ix[ll>=0];yy=ll[ll>=0]
                    for m,s in sc.items():
                        rows.append(dict(**common,endpoint=end,method=m,**met.metrics(yy,s[jj],names[jj],end.startswith("shared"))))
                for m,s in sc.items():
                    ranks=(rankdata(s,method="average")-1)/(len(names)-1)
                    for d,rank,lv in zip(compat,ranks[ix],by_key[key]["recorded_receptor_compat"]):
                        drug_rows.append(dict(**common,drug=d,method=m,label=int(lv),percentile=float(rank)))
                for m in ("frozen_dev_pool_prior","coverage_matched_pool_prior"):
                    for end,jj in (("shared_all",np.arange(len(names))),("shared_mapped",np.flatnonzero(mapped))):
                        s=sc[m][jj];u=sc[PRIMARY][jj];nm=names[jj]
                        t1=set(nm[np.lexsort((nm,-u))[:25]]);t2=set(nm[np.lexsort((nm,-s))[:25]])
                        similarity.append(dict(**common,endpoint=end,control=m,spearman=float(spearmanr(u,s).statistic),top25_overlap=len(t1&t2)))
        print(f"Batch {b.batch}/5: verified {b.n_pairs} pairs"+("" if a.check_only else " and evaluated frozen scores"),flush=True)
    req(len(keys)==303 and set(keys)==set(pairs.index),"External patient coverage incomplete")
    if a.check_only:
        print("CHECKS PASSED — all score bytes, axes and label coverage; no metrics");return
    df=pd.DataFrame(rows);req(len(df)==303*len(ENDPOINTS)*len(METHODS) and not df.duplicated(["patient_key","endpoint","method"]).any(),"Metric table incomplete")
    req(df.loc[(df.endpoint=="recorded_receptor_compat")&(df.method==PRIMARY),"auc"].count()==207,"Unexpected compatibility eligibility")
    # Add pooled descriptive group without changing per-patient record.
    def pooled(d):return pd.concat([d,d.assign(cohort="ALL_EXTERNAL")],ignore_index=True)
    primary=pooled(df);sens=pooled(df[~df.exclude_B]);summary=summarize(primary);sensitivity=summarize(sens)
    pc=compare(primary,met,True);psc=compare(sens,met,False)
    dw=pd.DataFrame(drug_rows);within=[]
    for (c,d,m),g in dw.groupby(["cohort","drug","method"],sort=True):
        known=g[g.label>=0];result=met.metrics(known.label.to_numpy(int),known.percentile.to_numpy(float),known.patient_key.to_numpy(),False)
        within.append(dict(cohort=c,drug=d,method=m,n_total_patients=len(g),n_unknown=int((g.label<0).sum()),n_negative=int((g.label==0).sum()),**result))
    within=pd.DataFrame(within)
    coverage=evaluated.groupby(["cohort","endpoint"]).evaluable.agg(n_patients="size",n_evaluable="sum").reset_index()
    # Keep raw rows and all predeclared controls, regardless of outcome.
    tables={"per_patient.csv":df,"summary.csv":summary,"sensitivity_exclude_B_summary.csv":sensitivity,
        "paired_comparisons.csv":pc,"sensitivity_exclude_B_paired.csv":psc,"receptor_labels.csv":lab,"receptor_label_counts.csv":audit,
        "receptor_patient_coverage.csv":coverage,"within_drug_percentiles.csv":dw,"within_drug_summary.csv":within,"ranking_similarity.csv":pd.DataFrame(similarity)}
    a.out.mkdir(parents=True,exist_ok=False)
    for name,table in tables.items():table.to_csv(a.out/name,index=False)
    (a.out/"evaluation_policy.json").write_text(json.dumps(POLICY,indent=2)+"\n",encoding="utf-8")
    info=dict(status="PASS_EXTERNAL_EVALUATION",n_patients=303,n_excluding_B=291,n_candidates=10755,n_mapped=884,n_reference=17,
        n_mapped_reference=16,n_compat_rules=10,n_recorded_receptor_evaluable=207,cohort_counts=EXPECTED,
        score_receipt_sha256=SCORE_SHA,config_sha256=CONFIG_SHA,policy=POLICY,script_sha256=sha(Path(__file__)),input_sha256=inputs,
        output_sha256={x.name:sha(x) for x in sorted(a.out.iterdir()) if x.is_file()},elapsed_seconds=time.time()-t0,command=sys.argv,
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (a.out/"run_info.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(summary[(summary.cohort=="ALL_EXTERNAL")].to_string(index=False),flush=True)
    print(coverage.to_string(index=False),flush=True)
    print(json.dumps({k:v for k,v in info.items() if k not in ("input_sha256","output_sha256","policy")},indent=2),flush=True)
    print("CHECKS PASSED — external evaluation complete; no model tuning or clinical-response claim",flush=True)
if __name__=="__main__":main()
