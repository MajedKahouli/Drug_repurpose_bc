"""JBHI-03838-2026: matched individual vs donor-pooled gene-signature ranking.
Uses successful 07d features and frozen donor-selected V3 settings. No inner
grid refit, no GPU, no original output modification. Prior is primary; EN and
blend are controlled secondary comparisons, not a new nested optimization.
Run from the project root in repurpose-revision.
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
from scipy.stats import hypergeom, wilcoxon, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("major_revision")
EXPECTED_CONFIG = "1509dd2c604e80b6472973a8613c2006c817f0644864ef9d028cd7cd1e3578e9"
EXPECTED_OUTPUTS = {
    "proximity_values.csv.gz": "ef5b482a496c3329b798671e9705c40b6ab7e69823dab6e1e05af98a5d084514",
    "profile_checks.csv": "85f06362c9d29e2502f3330d8af580a3c18eeef6be1bb310e785d752710014b7",
    "null_checkpoint.npz": "862d4e3458cfafe993598028a8d10ac0e053d19a955f0a89eea0bd060b7d8d07",
}
SCOPES = ("individual", "cohort", "subgroup")
METHODS = ("prior", "en", "blend")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_path(p):
    return str(p).replace("\\","/")


def basename(p):
    return normalize_path(p).split("/")[-1]


def load_v3(path):
    spec = importlib.util.spec_from_file_location("v3",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(y,s,names,top):
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float); names=np.asarray(names)
    require(len(y)==len(s)==len(names) and np.isfinite(s).all() and set(np.unique(y))<={0,1},"Invalid metrics inputs")
    npos=int(y.sum())
    valid=0<npos<len(y)
    r=dict(n_candidates=len(y),n_positives=npos,
           auc=roc_auc_score(y,s) if valid else np.nan,
           ap=average_precision_score(y,s) if valid else np.nan)
    if top:
        order=np.lexsort((names,-s))
        for k in (10,25,50):
            require(k<=len(y),"Invalid Top-k size")
            cut=s[order[k-1]]; above=s>cut; tied=s==cut
            r[f"hit{k}"]=int(y[order[:k]].any())
            r[f"tie_expected_hit{k}"]=1.0 if y[above].any() else float(
                hypergeom.sf(0,int(tied.sum()),int(y[tied].sum()),k-int(above.sum())))
        r["first_positive_rank"]=int(np.flatnonzero(y[order])[0]+1) if npos else np.nan
    return r


def holm(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan)
    i=np.flatnonzero(np.isfinite(p)); i=i[np.argsort(p[i],kind="stable")]
    out[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(i)-np.arange(len(i)))))
    return out


def paired(d):
    rows=[]
    for (endpoint,method),g in d.groupby(["endpoint","method"],sort=True):
        pivot=g.pivot(index="patient",columns="profile_scope",values="auc")
        for control in ("cohort","subgroup"):
            x=(pivot["individual"]-pivot[control]).dropna().to_numpy(float)
            # Patients with a single proxy class excluded from all methods.
            row=dict(endpoint=endpoint,method=method,control=control,n_evaluable=len(x),
                     mean_delta_auc=float(x.mean()) if len(x) else np.nan,
                     median_delta_auc=float(np.median(x)) if len(x) else np.nan,
                     wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),ties=int((np.abs(x)<=1e-12).sum()),
                     nominal_p=float(wilcoxon(x).pvalue) if len(x) and (x!=0).any() else np.nan)
            if endpoint.startswith("shared_"):
                h=g.pivot(index="patient",columns="profile_scope",values="hit25")
                diff=h["individual"]-h[control]
                row.update(top25_mean_delta=float(diff.mean()),top25_individual_only=int((diff==1).sum()),
                           top25_control_only=int((diff==-1).sum()))
            rows.append(row)
    df=pd.DataFrame(rows)
    df["holm_p_exploratory"]=holm(df.nominal_p)
    return df


def self_test():
    # Exact tie-aware top-k, AUROC and single-class behavior.
    n=np.array([f"d{i:02d}" for i in range(50)])
    y=np.zeros(50,int); y[-1]=1
    s=np.zeros(50)
    a=metrics(y,s,n,True)
    require(abs(a["auc"]-.5)<1e-12 and abs(a["tie_expected_hit25"]-.5)<1e-12 and a["hit25"]==0,"Tie test failed")
    require(metrics(y,y.astype(float),n,True)["auc"]==1.0,"AUROC test failed")
    require(np.isnan(metrics(np.zeros(10),np.ones(10),n[:10],False)["auc"]),"Single class test failed")
    require(np.allclose(holm([.03,.01,.04]),[.06,.03,.06]),"Holm test failed")
    print("SELF-TEST PASS: metric polarity, tie-aware Top-k, single-class exclusions, Holm correction")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--features",type=Path,default=ROOT/"02_experiments/pooled_proximity_full")
    p.add_argument("--prepared",type=Path,default=ROOT/"02_experiments/pooled_signatures")
    p.add_argument("--pooled",type=Path,default=ROOT/"02_experiments/pooled_reversal_overlap")
    p.add_argument("--corrected",type=Path,default=ROOT/"02_experiments/proximity_full_benchmark")
    p.add_argument("--labels",type=Path,default=ROOT/"03_results/clinical_labels/fold_labels.csv.gz")
    p.add_argument("--pred-root",type=Path,default=ROOT/"02_experiments/nested_lopo")
    p.add_argument("--v3",type=Path,default=Path(__file__).with_name("06a_nested_lopo_v3.py"))
    p.add_argument("--out",type=Path)
    p.add_argument("--patient",default="all",help="Use one patient for a pilot, all for scientific results")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test();return
    if a.out is None:
        a.out=ROOT/"03_results"/("pooled_ranking_evaluation" if a.patient=="all" else "pooled_ranking_pilot")
    a.out.mkdir(parents=True,exist_ok=True)
    require(not any(a.out.iterdir()),"Output directory is not empty; choose a new --out (never overwrite results)")
    start=time.time(); hashes={}
    def record(f):
        k=str(f)
        if k not in hashes: hashes[k]=sha(f)
        return hashes[k]
    info=read_json(a.features/"run_info.json")
    record(a.features/"run_info.json")
    require(info["status"]=="PASS" and info["n_profiles"]==129 and info["n_candidates"]==10755 and info["n_scored_drugs"]==884 and info["n_null"]==1000,
            "Need completed full 07d run, not pilot")
    require(info["max_historical_raw_error"]<1e-10 and info["max_direct_null_difference"]<1e-12,"07d numerical validation failed")
    config_path=a.features/"checkpoint_config.json"
    require(record(config_path)==info["config_sha256"]==EXPECTED_CONFIG,"07d config differs from verified full run")
    config=read_json(config_path)
    require(not config["pilot"] and config["n_null"]==1000,"Invalid 07d configuration")
    require(info["output_sha256"]==EXPECTED_OUTPUTS,"07d outputs differ from verified full run")
    for name,digest in info["output_sha256"].items():
        require(record(a.features/name)==digest,f"07d output hash mismatch: {name}")
    known={normalize_path(k):v for k,v in config["inputs_sha256"].items()}
    def upstream(f):
        key=normalize_path(f)
        candidates=[v for k,v in known.items() if k==key]
        if not candidates:
            candidates=[v for k,v in known.items() if key.endswith("/"+k) or k.endswith("/"+key)]
        require(len(candidates)==1 and candidates[0]==record(f),f"07d upstream input hash mismatch: {f}")
    manifest_path=a.prepared/"pool_manifest.csv"; upstream(manifest_path)
    manifest=pd.read_csv(manifest_path,keep_default_na=False)
    require(len(manifest)==86 and manifest.profile.is_unique,"Invalid prepared pooling manifest")
    manifest=manifest.set_index("profile")
    pc=pd.read_csv(a.features/"profile_checks.csv",keep_default_na=False)
    require(len(pc)==129 and pc.profile.is_unique and (pc.n_scored==884).all(),"Invalid 07d feature checks")
    pc=pc.set_index("profile")
    oldpaths=sorted(a.corrected.glob("features_*.parquet"))
    ids=[f.stem[9:] for f in oldpaths]
    require(len(ids)==len(set(ids))==43,"Expected 43 original corrected profiles")
    expected={f"{pid}__{s}" for pid in ids for s in SCOPES}
    require(set(pc.index)==set(config["profiles"])==expected and set(manifest.index)=={f"{pid}__{s}" for pid in ids for s in ("cohort","subgroup")},"Profile IDs differ")
    require({f.stem[9:] for f in a.features.glob("features_*.parquet")}==expected,"Full 07d feature files missing or extra")
    # V3 configurations were selected from outer-fold donors only, using original
    # corrected individual scores. Validate matching archived inputs and selected
    # configuration against the saved donor-only inner grid.
    v3hashes={f.name:record(f) for f in oldpaths+[a.labels,a.v3]}
    saved={}
    for mode in ("shared","compat"):
        folder=a.pred_root/f"full_{mode}_v3"
        vmeta=read_json(folder/"run_info.json"); record(folder/"run_info.json")
        require(vmeta["mode"]==mode and {basename(k):v for k,v in vmeta["hashes"].items()}==v3hashes,f"V3 input provenance mismatch: {mode}")
        perf=pd.read_csv(folder/"per_patient.csv");record(folder/"per_patient.csv")
        require(len(perf)==129 and not perf.duplicated(["patient","method"]).any() and set(perf.patient)==set(ids),"Incomplete V3 performance table")
        saved[mode]=(folder,perf)
    lab=pd.read_csv(a.labels,keep_default_na=False)
    outer=lab.loc[lab.inner_patient.eq("")].copy()
    require(len(outer)==43*43*17 and set(outer.patient_id)==set(ids) and set(outer.outer_patient)==set(ids),"Outer label dimensions invalid")
    require(not outer.duplicated(["outer_patient","patient_id","drug"]).any() and (outer.shared_reference_label==1).all(),"Invalid label rows")
    ref=set(outer.drug); require(len(ref)==17,"Expected 17 reference names")
    v3=load_v3(a.v3)
    X={}; B={}; counts=None; names=None; mapped=None; provenance=[]
    for key in sorted(expected):
        f=a.features/f"features_{key}.parquet"
        require(record(f)==pc.loc[key,"feature_sha256"],f"07d feature hash mismatch: {key}")
        fr=pd.read_parquet(f).sort_values("drug").reset_index(drop=True)
        require(len(fr)==10755 and fr.drug.is_unique,"Invalid candidate universe")
        if names is None:
            names=fr.drug.to_numpy()
            mapped=fr.prox_z.notna().to_numpy()
            counts=fr.n_targets_hit.to_numpy()
        require(np.array_equal(fr.drug.to_numpy(),names) and np.array_equal(fr.prox_z.notna().to_numpy(),mapped) and np.array_equal(fr.prox_raw.notna().to_numpy(),mapped),"Candidate coverage differs")
        require(np.array_equal(fr.n_targets_hit.to_numpy(),counts) and int(mapped.sum())==884,"Target coverage differs")
        require(np.isfinite(fr[["reversal_score","jaccard"]]).all().all() and np.isfinite(fr.loc[mapped,["prox_z","prox_raw"]]).all().all(),"Invalid features")
        require((fr.reversal_score.abs()<=1+1e-7).all() and fr.jaccard.between(0,1).all(),"Invalid reversal/overlap ranges")
        pid,scope=key.split("__")
        src=(a.corrected/f"features_{pid}.parquet") if scope=="individual" else (a.pooled/f"features_{key}.parquet")
        upstream(src)
        previous=pd.read_parquet(src).sort_values("drug").reset_index(drop=True)
        prev_cols=sorted(set(previous.columns)-{"prox_z","prox_raw"})
        require(set(fr.columns)-{"prox_z","prox_raw"}==set(prev_cols),"Unintended feature-column change")
        pd.testing.assert_frame_equal(fr[prev_cols],previous[prev_cols],check_exact=True)
        if scope=="individual":
            require(np.allclose(fr.loc[mapped,"prox_raw"],previous.loc[mapped,"prox_raw"],rtol=0,atol=1e-10),"Individual raw distance changed")
        r=v3.z(fr.reversal_score); pr=v3.z(-fr.prox_z); o=v3.z(fr.jaccard)
        b=(.6*r+.2*pr+.2*o).to_numpy()
        require(np.isfinite(b).all(),"Nonfinite prior")
        X[key]=np.column_stack([b,fr.reversal_score,fr.jaccard,fr.prox_z]); B[key]=b
        provenance.append(dict(profile=key,source_sha256=record(src),feature_sha256=record(f),n_mapped=int(mapped.sum())))
    sy=np.isin(names,list(ref)).astype(int)
    require(sy.sum()==17 and sy[mapped].sum()==16,"Shared reference counts disagree")
    name_to_ix={n:i for i,n in enumerate(names)}
    # Validate all pool membership against the exact outer-fold proxy labels;
    # no test profile can appear in pooled donor signatures.
    groups={}; same_donors={}
    for pid in ids:
        ol=outer[outer.outer_patient.eq(pid)]
        g=ol[["patient_id","role","group_proxy"]].drop_duplicates()
        require(len(g)==43 and g.patient_id.is_unique,"Invalid outer group assignments")
        train=set(g.loc[g.role.eq("train"),"patient_id"]); test=set(g.loc[g.role.eq("test"),"patient_id"])
        require(train==set(ids)-{pid} and test=={pid},"Outer roles mismatch")
        group=g.loc[g.patient_id.eq(pid),"group_proxy"].iloc[0]
        same=set(g.loc[g.role.eq("train")&g.group_proxy.eq(group),"patient_id"])
        require(len(same)>0,"Empty subgroup donor pool")
        groups[pid]=group; same_donors[pid]=same
        for scope,donors in (("cohort",train),("subgroup",same)):
            m=manifest.loc[f"{pid}__{scope}"]
            d=m.donors.split(";")
            require(m.held_out_patient==pid and m.scope==scope and m.group_proxy==group and len(d)==m.n_donors==len(donors) and set(d)==donors and pid not in d,"Pool member leakage or mismatch")
    print("All 129 feature hashes, original features, coverage and 86 donor pools verified.",flush=True)
    use=ids if a.patient=="all" else [a.patient]
    require(set(use)<=set(ids),"Unknown pilot patient")
    rows=[]; config_rows=[]; alignment=[]; outputs=[]
    pred_dir=a.out/"predictions";pred_dir.mkdir()
    for mode in ("shared","compat"):
        folder,perf=saved[mode]
        for pid in use:
            train=[j for j in ids if j!=pid]
            ol=outer[outer.outer_patient.eq(pid)]
            pp=perf[(perf.patient==pid)&(perf.method=="blend")].iloc[0]
            C,alpha,w=float(pp.C),float(pp.alpha),float(pp.weight)
            gridpath=folder/f"{pid}_inner_grid.csv";record(gridpath)
            grid=pd.read_csv(gridpath)
            require(len(grid)==60 and not grid.duplicated(["C","alpha","weight"]).any(),"Invalid inner V3 grid")
            best=grid.sort_values(["mean_auc","weight","C","alpha"],ascending=[False,True,True,True]).iloc[0]
            require(np.allclose([C,alpha,w],[best.C,best.alpha,best.weight],rtol=0,atol=1e-12),"Selected settings do not match donor-only inner grid")
            require(0<=w<=1 and C>0 and 0<=alpha<=1,"Invalid frozen settings")
            if mode=="shared":
                ix=np.arange(len(names)); y=sy
                train_y=np.tile(sy,len(train))
            else:
                known=ol.loc[ol.compatibility_label.ge(0)]
                mat=known.pivot(index="patient_id",columns="drug",values="compatibility_label").reindex(index=ids)
                require(mat.shape==(43,10) and mat.notna().all().all(),"Expected 10 known proxy labels per patient")
                ix=np.array([name_to_ix[d] for d in sorted(mat.columns)],dtype=int)
                mat=mat.reindex(columns=names[ix])
                y=mat.loc[pid].to_numpy(dtype=int)
                train_y=mat.loc[train].to_numpy(dtype=int).ravel()
            train_X=np.concatenate([X[j+"__individual"][ix] for j in train])
            require(len(train_X)==len(train_y) and len(np.unique(train_y))==2,"Invalid outer training set")
            # Same outer-trained EN + fixed donor-only settings for all three
            # profile scopes. Do NOT fit pooled test profiles or tune for them.
            model=v3.DeterministicEN(C,alpha).fit(train_X,train_y)
            require(model.kkt<=1e-6,"Outer optimizer did not converge")
            config_rows.append(dict(patient=pid,mode=mode,group=groups[pid],n_train=42,n_subgroup_donors=len(same_donors[pid]),
                                    C=C,alpha=alpha,weight=w,kkt=model.kkt,train_patients=";".join(train),
                                    training_label_count=len(train_y),training_positives=int(train_y.sum())))
            pred=pd.DataFrame(dict(drug=names[ix],label=y,ppi_mapped=mapped[ix]))
            scores={}
            for scope in SCOPES:
                key=f"{pid}__{scope}"
                b=B[key][ix]
                en=model.predict_proba(X[key][ix])[:,1]
                blend=(1-w)*v3.mm(b)+w*en
                scores[scope]={"prior":b,"en":en,"blend":blend}
                for method,score in scores[scope].items():
                    require(np.isfinite(score).all(),"Invalid prediction")
                    pred[f"{scope}_{method}"]=score
                    endpoints=[("shared_all",np.ones(len(ix),bool)),("shared_mapped",mapped[ix])] if mode=="shared" else [("compat",np.ones(len(ix),bool))]
                    for endpoint,keep in endpoints:
                        rows.append(dict(patient=pid,group=groups[pid],endpoint=endpoint,profile_scope=scope,method=method,
                                         **metrics(y[keep],score[keep],names[ix][keep],mode=="shared")))
            # Ranking differentiation is not evidence of efficacy. Record
            # score correlation and Top-25 overlap across equal candidates.
            if mode=="shared":
                for endpoint,keep in (("shared_all",np.ones(len(ix),bool)),("shared_mapped",mapped[ix])):
                    labels=names[ix][keep]
                    for method in METHODS:
                        own=scores["individual"][method][keep]
                        aa=set(labels[np.lexsort((labels,-own))[:25]])
                        for scope in ("cohort","subgroup"):
                            other=scores[scope][method][keep]
                            bb=set(labels[np.lexsort((labels,-other))[:25]])
                            rho=float(spearmanr(own,other).statistic) if np.unique(own).size>1 and np.unique(other).size>1 else np.nan
                            alignment.append(dict(patient=pid,endpoint=endpoint,method=method,control=scope,spearman=rho,
                                                  top25_overlap=len(aa&bb),top25_jaccard=len(aa&bb)/len(aa|bb)))
            dest=pred_dir/f"{mode}_{pid}.parquet";pred.to_parquet(dest,index=False)
            outputs.append(dest)
            print(mode,pid,"KKT",f"{model.kkt:.2g}","donors",len(same_donors[pid]),flush=True)
    d=pd.DataFrame(rows)
    require(len(d)==len(use)*27 and not d.duplicated(["patient","endpoint","profile_scope","method"]).any(),"Incomplete paired metrics")
    if a.patient=="all":
        require(d.loc[d.endpoint.eq("compat")].groupby(["profile_scope","method"]).auc.count().eq(28).all(),"Unexpected compatibility evaluability")
    ag=d.groupby(["endpoint","profile_scope","method"],sort=True).agg(
        n_patients=("patient","size"),n_evaluable=("auc","count"),mean_auc=("auc","mean"),median_auc=("auc","median"),
        mean_ap=("ap","mean"),median_ap=("ap","median")).reset_index()
    for col in ("hit10","hit25","hit50","tie_expected_hit10","tie_expected_hit25","tie_expected_hit50","first_positive_rank"):
        if col in d:
            ag=ag.merge(d.groupby(["endpoint","profile_scope","method"])[col].mean().rename(col).reset_index(),on=["endpoint","profile_scope","method"])
    comparisons=paired(d) if a.patient=="all" else pd.DataFrame()
    al=pd.DataFrame(alignment)
    als=al.groupby(["endpoint","method","control"]).agg(
        mean_spearman=("spearman","mean"),mean_top25_overlap=("top25_overlap","mean"),mean_top25_jaccard=("top25_jaccard","mean")).reset_index()
    tables={"per_patient.csv":d,"summary.csv":ag,"paired_comparisons.csv":comparisons,"outer_refit_checks.csv":pd.DataFrame(config_rows),
            "input_feature_checks.csv":pd.DataFrame(provenance),"ranking_similarity.csv":al,"ranking_similarity_summary.csv":als}
    for filename,table in tables.items():
        dest=a.out/filename;table.to_csv(dest,index=False);outputs.append(dest)
    result=dict(status="PASS",scope="Full matched comparison" if a.patient=="all" else "Single-patient pilot only",
                n_patients=len(use),n_profiles_verified=129,n_candidate_compounds=10755,n_proximity_mapped=884,
                n_shared_reference=17,n_mapped_reference=16,n_compat_known_per_patient=10,
                n_compat_evaluable=int(d[(d.endpoint=="compat")&(d.method=="prior")&(d.profile_scope=="individual")].auc.count()),
                max_kkt=float(pd.DataFrame(config_rows).kkt.max()),elapsed_seconds=time.time()-start,
                command=sys.argv,script_sha256=sha(Path(__file__)),
                versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                input_sha256=hashes,output_sha256={str(f.relative_to(a.out)):sha(f) for f in outputs},
                limitations=[
                    "Primary comparison: fixed prior (0.60/0.20/0.20) standardized within the full candidate profile, with missing proximity set to neutral after scaling. Mapped analysis restricts scores after full-universe scoring.",
                    "All profiles use 07d's matched null scheme. EN and blend are secondary matched counterfactuals: refit on 42 individual donor profiles with originally selected donor-only V3 C/alpha/lambda, then score each scope. Settings are frozen, not newly optimized on revised proximity or separately tuned for the pooled methods. No held-out labels used for fitting or hyperparameter selection.",
                    "Shared retrieval labels are identical across patients, so agreement with approvals does not establish personalized therapeutic response. Non-reference candidates are unlabeled rather than demonstrated ineffective.",
                    "Compatibility uses ten rule-labeled reference drugs and expression-derived receptor proxies, not measured status or response; single-class cases are excluded from AUROC/AP for every method. Top-k not used for compatibility.",
                    "Cohort and subgroup profiles exclude the outer test patient; subgroup selection uses outer-fold expression proxies; historical preprocessing and conditional reversal reconstruction are retained.",
                    "Lexical tie-breaking for Top-k plus expected any-hit under uniformly random resolution of the boundary tie. Paired tests exploratory; overlapping LOPO folds and shared labels limit independence. Holm adjustment does not resolve those dependencies.",
                    "Ranking differentiation (Spearman/Top-25 overlap) does not imply better therapeutic relevance. All results, including weaker personal performance if observed, must be retained."])
    (a.out/"run_info.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(ag[["endpoint","profile_scope","method","n_evaluable","median_auc","mean_auc","mean_ap","hit25"]].to_string(index=False))
    if len(comparisons):
        print("\nPaired individual minus pooled AUROC:");print(comparisons[["endpoint","method","control","n_evaluable","mean_delta_auc","median_delta_auc","wins","losses"]].to_string(index=False))
    print(f"CHECKS PASSED — {len(use)} patient(s); {time.time()-start:.1f}s; {a.out}",flush=True)


if __name__=="__main__":
    main()
