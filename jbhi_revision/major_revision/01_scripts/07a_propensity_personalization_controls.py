"""Matched-fold drug propensity and personalization controls for IEEE JBHI revision.
Run from project root. Uses V3 selected hyperparameters, refits outer EN only.
No changes to original files, no inner-grid rerun, no GPU needed.
"""
import argparse, hashlib, importlib.util, json, math, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import hypergeom, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def load_v3(path):
    spec=importlib.util.spec_from_file_location("nested_lopo_v3",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def metrics(y, s, names, top):
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float)
    require(np.isfinite(s).all(),"Nonfinite prediction")
    npos=int(y.sum()); valid=0<npos<len(y)
    r=dict(n_candidates=len(y),n_positives=npos,
           auc=roc_auc_score(y,s) if valid else np.nan,
           ap=average_precision_score(y,s) if valid else np.nan)
    if top:
        order=np.lexsort((names,-s))
        for k in (10,25,50):
            r[f"hit{k}"]=int(y[order[:k]].any())
            # Expected any-hit under uniform resolution of a boundary tie.
            cut=s[order[k-1]]; above=s>cut; tied=s==cut
            r[f"tie_expected_hit{k}"]=1.0 if y[above].any() else float(hypergeom.sf(0,int(tied.sum()),int(y[tied].sum()),k-int(above.sum())))
    return r

def read_meta(pred_dir, mode, paths, labels, v3):
    run=pred_dir/f"full_{mode}_v3"
    meta=json.loads((run/"run_info.json").read_text())
    require(meta["mode"]==mode,"Wrong mode")
    expected={str(k).replace("\\","/").split("/")[-1]:v for k,v in meta["hashes"].items()}
    actual={p.name:sha(p) for p in paths+[labels,v3]}
    require(actual==expected,f"V3 declared input hashes do not match for {mode}")
    perf=pd.read_csv(run/"per_patient.csv")
    require(len(perf)==129 and not perf.duplicated(["patient","method"]).any(),"Unexpected V3 performance table")
    return run,perf

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--features",type=Path,default=Path("major_revision/02_experiments/proximity_full_benchmark"))
    p.add_argument("--labels",type=Path,default=Path("major_revision/03_results/clinical_labels/fold_labels.csv.gz"))
    p.add_argument("--pred-root",type=Path,default=Path("major_revision/02_experiments/nested_lopo"))
    p.add_argument("--v3",type=Path,default=Path(__file__).with_name("06a_nested_lopo_v3.py"))
    p.add_argument("--out",type=Path,default=Path("major_revision/03_results/propensity_personalization_controls"))
    p.add_argument("--patient",default="all")
    p.add_argument("--mode",choices=["all","shared","compat"],default="all")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    paths=sorted(a.features.glob("features_*.parquet"))
    require(len(paths)==43,"Expected 43 corrected parquet files")
    modes=["shared","compat"] if a.mode=="all" else [a.mode]
    saved={m:read_meta(a.pred_root,m,paths,a.labels,a.v3) for m in modes}
    v3=load_v3(a.v3)
    lab=pd.read_csv(a.labels,keep_default_na=False)
    outer_labels=lab[lab.inner_patient.eq("")].copy()
    require(len(outer_labels)==43*43*17,"Unexpected outer labels")
    ref=set(lab.drug); require(len(ref)==17,"Expected 17 reference names")
    ids=[]; Xs=[]; Bs=[]; counts=[]; comps=[]; masks=[]; names=None
    for f in paths:
        d=pd.read_parquet(f).sort_values("drug").reset_index(drop=True)
        require(len(d)==10755 and d.drug.is_unique,"Unexpected candidate universe")
        n=d.drug.to_numpy()
        if names is None: names=n
        require(np.array_equal(n,names),"Candidate universe mismatch")
        R=v3.z(d.reversal_score); P=v3.z(-d.prox_z); O=v3.z(d.jaccard); B=(.6*R+.2*P+.2*O).to_numpy()
        ids.append(f.stem[9:]); Xs.append(np.column_stack([B,d.reversal_score,d.jaccard,d.prox_z])); Bs.append(B)
        counts.append(d.n_targets_hit.to_numpy()); comps.append(np.column_stack([R,P,O])); masks.append(d.prox_z.notna().to_numpy())
    X=np.stack(Xs); B=np.stack(Bs); counts=np.stack(counts); comps=np.stack(comps); masks=np.stack(masks)
    require(len(set(ids))==43 and set(ids)==set(lab.patient_id),"Patient mismatch")
    require(np.array_equal(masks,np.broadcast_to(masks[0],masks.shape)),"Mapped universe differs by patient")
    mapped=masks[0]; require(mapped.sum()==884,"Expected 884 proximity-mapped compounds")
    require(np.array_equal(counts,np.broadcast_to(counts[0],counts.shape)),"Target count is not drug-static")
    sy=np.isin(names,list(ref)).astype(int); require(sy.sum()==17 and sy[mapped].sum()==16,"Unexpected reference counts")
    name_to_ix={n:i for i,n in enumerate(names)}
    rows=[]; checks=[]; fitted=[]; effects=[]
    use=list(range(len(ids))) if a.patient=="all" else [ids.index(a.patient)]
    for mode in modes:
        folder,perf=saved[mode]
        for oi in use:
            pid=ids[oi]; tr=np.array([j for j in range(43) if j!=oi])
            ol=outer_labels[outer_labels.outer_patient.eq(pid)]
            require(ol.patient_id.nunique()==43,"Outer label patients missing")
            require(set(ol[ol.role.eq("train")].patient_id)=={ids[j] for j in tr},"Train roles mismatch")
            require(set(ol[ol.role.eq("test")].patient_id)=={pid},"Test role mismatch")
            group=ol.drop_duplicates("patient_id").set_index("patient_id").group_proxy
            same=np.array([j for j in tr if group[ids[j]]==group[pid]],dtype=int)
            require(len(same)>0,"No subgroup donors")
            pp=perf[(perf.patient==pid)&(perf.method=="blend")].iloc[0]
            C,alpha,w=float(pp.C),float(pp.alpha),float(pp.weight)
            pred=pd.read_csv(folder/f"{pid}_predictions.csv").sort_values("drug").reset_index(drop=True)
            if mode=="shared":
                ix=np.arange(len(names)); y=sy
                train_X=X[tr].reshape(-1,X.shape[-1]); train_y=np.tile(sy,len(tr))
            else:
                # Only ten rule-labeled reference compounds, never score unknowns as negatives.
                known=ol[ol.compatibility_label.ge(0)]
                kn=known[known.patient_id.eq(pid)].sort_values("drug")
                ix=np.array([name_to_ix[n] for n in kn.drug],dtype=int)
                y=kn.compatibility_label.to_numpy()
                require(len(ix)==10,"Expected ten known proxy labels")
                mat=known.pivot(index="patient_id",columns="drug",values="compatibility_label").reindex(index=ids,columns=names[ix])
                require(mat.notna().all().all(),"Missing fold-specific proxy labels")
                train_X=X[tr][:,ix,:].reshape(-1,X.shape[-1]); train_y=mat.iloc[tr].to_numpy().ravel()
            require(np.array_equal(pred.drug.to_numpy(),names[ix]) and np.array_equal(pred.label.to_numpy(),y),"Saved predictions disagree with labels")
            require(np.max(np.abs(pred.prior.to_numpy()-B[oi,ix]))<1e-10,"Saved prior mismatch")
            # Matched refit: the same outer train set and frozen donor-selected V3 C/alpha/lambda.
            model=v3.DeterministicEN(C,alpha).fit(train_X,train_y)
            pr=model.predict_proba(X[:,ix,:].reshape(-1,X.shape[-1]))[:,1].reshape(43,len(ix))
            delta=float(np.max(np.abs(pr[oi]-pred.ml.to_numpy())))
            require(delta<1e-4,f"Outer EN refit differs from saved probabilities: {pid} {mode} {delta}")
            norm=np.stack([v3.mm(b[ix]) for b in B]); blends=(1-w)*norm+w*pr
            require(np.max(np.abs(blends[oi]-pred.blend.to_numpy()))<1e-4,"Blend refit mismatch")
            checks.append(dict(mode=mode,patient=pid,C=C,alpha=alpha,weight=w,kkt=model.kkt,
                               max_abs_probability_difference=delta,n_train=len(tr),subgroup=group[pid],n_subgroup_donors=len(same)))
            scores={"personal_prior":pred.prior.to_numpy(),"personal_en":pred.ml.to_numpy(),"personal_blend":pred.blend.to_numpy(),
                    "donor_mean_prior":B[tr][:,ix].mean(axis=0),
                    "donor_mean_en":pr[tr].mean(axis=0),"donor_mean_blend":blends[tr].mean(axis=0),
                    "subgroup_mean_prior":B[same][:,ix].mean(axis=0),
                    "subgroup_mean_en":pr[same].mean(axis=0),"subgroup_mean_blend":blends[same].mean(axis=0),
                    "target_count":counts[0,ix],"target_presence":(counts[0,ix]>0).astype(float),
                    "ppi_coverage":mapped[ix].astype(float),
                    "reversal_only":comps[oi,ix,0],"proximity_only":comps[oi,ix,1],"overlap_only":comps[oi,ix,2]}
            if mode=="compat":
                scores["donor_proxy_frequency"]=mat.iloc[tr].mean(axis=0).to_numpy()
            scopes=[("shared_all",np.ones(len(ix),dtype=bool)),("shared_mapped",mapped[ix])] if mode=="shared" else [("compat",np.ones(len(ix),dtype=bool))]
            for scope,keep in scopes:
                for method,s in scores.items():
                    rows.append(dict(scope=scope,patient=pid,group=group[pid],method=method,
                                     **metrics(y[keep],s[keep],names[ix][keep],mode=="shared")))
                # Cross-profile substitution (fixed model; donor profiles were available at training).
                # Compare observed to all-other-profile average, and same-proxy-group average.
                if 0<y[keep].sum()<keep.sum():
                    for method,mat_scores,personal in [("prior",B[:,ix],pred.prior.to_numpy()),("en",pr,pred.ml.to_numpy()),("blend",blends,pred.blend.to_numpy())]:
                        own=roc_auc_score(y[keep],personal[keep])
                        v=np.array([roc_auc_score(y[keep],s[keep]) for s in mat_scores])
                        effects.append(dict(scope=scope,patient=pid,method=method,group=group[pid],own_auc=own,
                            other_profile_mean_auc=float(v[tr].mean()),same_group_profile_mean_auc=float(v[same].mean()),
                            own_minus_other=float(own-v[tr].mean()),own_minus_same_group=float(own-v[same].mean()),
                            n_other=len(tr),n_same_group=len(same)))
            print(mode,pid,"KKT",f"{model.kkt:.2g}","prob_delta",f"{delta:.2g}",flush=True)
            pd.DataFrame(rows).to_csv(a.out/"per_patient.csv",index=False)
            pd.DataFrame(checks).to_csv(a.out/"outer_refit_checks.csv",index=False)
            pd.DataFrame(effects).to_csv(a.out/"profile_substitution.csv",index=False)
    d=pd.DataFrame(rows)
    ag=d.groupby(["scope","method"],sort=True).agg(n_patients=("patient","size"),n_evaluable=("auc","count"),mean_auc=("auc","mean"),median_auc=("auc","median"),mean_ap=("ap","mean"),median_ap=("ap","median")).reset_index()
    for col in ["hit10","hit25","hit50","tie_expected_hit10","tie_expected_hit25","tie_expected_hit50"]:
        if col in d: ag=ag.merge(d.groupby(["scope","method"])[col].mean().rename(col).reset_index(),on=["scope","method"])
    ag.to_csv(a.out/"summary.csv",index=False)
    comp=[]
    for scope,g in d.groupby("scope"):
        pivot=g.pivot(index="patient",columns="method",values="auc")
        for method in ["prior","en","blend"]:
            for control in ["donor_mean","subgroup_mean"]:
                x=(pivot[f"personal_{method}"]-pivot[f"{control}_{method}"]).dropna()
                pval=float(wilcoxon(x).pvalue) if len(x) and (x!=0).any() else np.nan
                comp.append(dict(scope=scope,personal=f"personal_{method}",control=f"{control}_{method}",n=len(x),
                                 mean_delta=float(x.mean()),median_delta=float(x.median()),improved=int((x>1e-12).sum()),worse=int((x< -1e-12).sum()),nominal_p=pval))
    pd.DataFrame(comp).to_csv(a.out/"paired_auc_comparisons.csv",index=False)
    e=pd.DataFrame(effects)
    if len(e): e.groupby(["scope","method"]).agg(n=("patient","size"),mean_own_auc=("own_auc","mean"),
                      mean_other_auc=("other_profile_mean_auc","mean"),mean_same_group_auc=("same_group_profile_mean_auc","mean"),
                      mean_delta_other=("own_minus_other","mean"),mean_delta_same_group=("own_minus_same_group","mean")).reset_index().to_csv(a.out/"profile_substitution_summary.csv",index=False)
    info=dict(status="PASS",command=sys.argv,python=platform.python_version(),versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
              hashes={str(f):sha(f) for f in paths+[a.labels,a.v3,Path(__file__)]+[f for mode in modes for f in sorted(saved[mode][0].glob("*_predictions.csv"))]+[saved[mode][0]/"per_patient.csv" for mode in modes]+[saved[mode][0]/"run_info.json" for mode in modes]},
              notes=["No inner grid refit. Matched counterfactual: ensemble donor scores using same outer-trained model and donor-selected configuration; not an independently optimized cohort model.",
                     "Subgroups use fold-specific receptor expression proxies, not measured receptor status. Donor-average score is not a pooled transcriptomic-signature analysis.",
                     "Shared labels identical for every patient; retrieval is not clinical response. Compatibility is a ten-drug expression-rule proxy endpoint; exclude single-class patients from AUC/AP, no Top-k.",
                     "Mapped restriction uses same 884 drugs and 16 reference compounds for every method, no separate fitting. Annotation count and coverage are drug-static.",
                     "Lexical tie-breaking for ordinary Top-k, expected any-hit under random boundary ties reported separately.",
                     "Profile substitution uses each other patient's scores from same outer-trained model, which was trained on those donors. Descriptive alignment control, not independent test or formal permutation inference.",
                     "Paired Wilcoxon p-values nominal/exploratory; overlapping LOPO fits, multiple comparisons, and selection mean they are not confirmatory."])
    (a.out/"run_info.json").write_text(json.dumps(info,indent=2))
    print(ag.to_string(index=False)); print("CHECKS PASSED")

if __name__=="__main__":
    main()
