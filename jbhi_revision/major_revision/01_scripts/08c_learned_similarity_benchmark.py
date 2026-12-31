"""JBHI-03838-2026: Step 08c, matched DrSim-style learned similarity.

Adaptation of Wei et al., Genomics Proteomics Bioinformatics 20(5), 2022,
doi:10.1016/j.gpb.2022.09.006. External reference compound IDs train PCA/LDA;
patient profiles and clinical/approval labels never fit these projections.
No downloading, no overwriting historical artifacts, no pickle loading.
Run from project root, with 08b and 07e scripts unchanged in 01_scripts.
"""
import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

ROOT = Path("major_revision")
B_SHA = "9ae4706165bd1f304d28e7bb159ab7b2583182010cbebb6f74ac136fcd5ac5ca"
B_RUN_SHA = "efe31440a1fba25bc80665f48b09be529054829ef6d2ee723f48314e6712696d"
CACHE_SHA = "0b53a64b38c5369ee1e7234b31aff63a6bdc75616b2a37245e231be92aa2571a"
GCTX_SHA = "b293f3fb7c2298a60526de727e5400d8400af4b77a23c4ed2116f86199fb45e8"
METHODS = ("drsim_adapted_pca_lda", "pca_only_median")
PCA_VARIANCE = 0.95
LDA_TOL = 1e-4
LIMITS = [
    "DrSim-style implementation, not an exact reproduction of the published end-to-end method. All archived MCF7 time points/doses are pooled to preserve the 10,755-compound universe, rather than separate 6 h/24 h models. No background-score P values or published clinical response prediction protocol.",
    "Same 957 observed shared genes as 08b; L2-normalize each physical perturbation and patient query on these genes. Each physical GCTX row is used once in learning, including singleton drug classes; historical cleaned-ID multiplicity is used only for the 977-gene consensus verification.",
    "PCA retains 95% reference-only variance; SVD LDA uses compound IDs (not approvals), tolerance 1e-4. These choices are fixed before scoring; no patient-level, clinical or approval data fit or select the representation.",
    "Score using uncentered linear PCA and LDA axes, so a sign-flipped query exactly flips the cosine score. Each drug reference is a coordinate-wise median of its projected signatures. PCA-only median is a matched control. Zero transformed profiles receive neutral score. These are implementation choices for this adaptation.",
    "Reference identities are known at training, because the task is ranking known compounds, not generalization to unseen drugs. Patient data are queries only. The historical patient preprocessing is retained.",
    "Evaluation endpoints match 08b: shared approvals on all and mapped candidates plus receptor-expression proxy compatibility among 10 drugs (28 evaluable patients). These are retrospective agreement measures, not treatment responses.",
    "Paired AUROC tests are exploratory, limited by shared labels, overlapping folds and a small cohort; Holm adjustment within the 15 comparisons specified for this step. All prior benchmarks are frozen; no tuning based on comparative results.",
]

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    require(np.isfinite(x).all(), "Nonfinite input")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.)

def extract(ds, row_idx, chosen, transpose, block=256):
    # One bounded pass; output contains physical signatures, NOT the entire GCTX.
    out = np.empty((len(chosen), len(row_idx)), dtype=np.float32)
    groups = chosen // block
    cuts = np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
    for k,(i,j) in enumerate(zip(cuts[:-1],cuts[1:])):
        ids = chosen[i:j]
        lo,hi = int(ids[0]),int(ids[-1])+1
        if transpose:
            v = np.asarray(ds[lo:hi,:])[ids-lo][:,row_idx]
        else:
            v = np.asarray(ds[:,lo:hi])[:,ids-lo][row_idx,:].T
        require(np.isfinite(v).all(), "Nonfinite source signature")
        out[i:j] = v
        if k%150 == 0 or j==len(chosen):
            print(f"Reference extraction {j}/{len(chosen)}", flush=True)
    return out

def weighted_consensus(v, di, w, n_drugs):
    v = normalize(v)
    sums = np.zeros((n_drugs,v.shape[1]),dtype=np.float64)
    counts = np.zeros(n_drugs,dtype=np.float64)
    np.add.at(sums,di,v*w[:,None])
    np.add.at(counts,di,w)
    require((counts>0).all(),"Missing compound in reconstructed references")
    return normalize(sums/counts[:,None])

def medians(v, labels, n_drugs):
    order = np.argsort(labels,kind="stable")
    counts = np.bincount(labels,minlength=n_drugs)
    require((counts>0).all(),"Empty drug class")
    cuts = np.r_[0,np.cumsum(counts)]
    return np.stack([np.median(v[order[lo:hi]],axis=0) for lo,hi in zip(cuts[:-1],cuts[1:])])

def fit_embedding(X, labels, n_drugs):
    # X contains only external reference signatures; no patients/approvals.
    V = normalize(X)
    pca = PCA(n_components=PCA_VARIANCE,svd_solver="full")
    Z = pca.fit_transform(V)
    P = pca.components_.T.copy()
    require(Z.shape[1]>0 and np.isfinite(Z).all(),"Invalid PCA")
    print(f"PCA retained {Z.shape[1]} axes ({pca.explained_variance_ratio_.sum():.6f} variance)",flush=True)
    lda = LinearDiscriminantAnalysis(solver="svd",tol=LDA_TOL)
    lda.fit(Z,labels)
    L = lda.scalings_[:,:min(Z.shape[1],n_drugs-1)].copy()
    require(L.ndim==2 and L.shape[1]>0 and np.isfinite(L).all(),"LDA has no finite directions")
    W = P @ L
    require(np.isfinite(W).all(),"Nonfinite learned axes")
    # Use linear (not affine) projection for score symmetry.
    A = medians(V@P,labels,n_drugs)
    B = medians(V@W,labels,n_drugs)
    require(np.isfinite(A).all() and np.isfinite(B).all(),"Invalid projected median")
    return dict(pca_axes=P,lda_axes=L,combined_axes=W,pca_medians=A,lda_medians=B,
                variance=pca.explained_variance_ratio_,
                counts=np.bincount(labels,minlength=n_drugs))

def scores(X, m):
    X = normalize(X)
    ans={}
    for name,axes,refs in ((METHODS[0],m["combined_axes"],m["lda_medians"]),
                           (METHODS[1],m["pca_axes"],m["pca_medians"])):
        ans[name] = np.clip(-(normalize(X@axes)@normalize(refs).T),-1.,1.)
        require(np.isfinite(ans[name]).all(),"Nonfinite similarity scores")
    return ans

def self_test():
    rng=np.random.default_rng(5108)
    V=rng.normal(size=(15,8)).astype(np.float32)
    rows=np.array([0,2,5,7]); chosen=np.array([0,2,3,6,12,14])
    for ds,t in ((V,True),(V.T,False)):
        require(np.array_equal(extract(ds,rows,chosen,t,block=4),V[chosen][:,rows]),"HDF5 orientation test failed")
    y=np.repeat(np.arange(4),8)
    X=rng.normal(size=(32,8))*0.5 + rng.normal(size=(4,8))[y]
    m=fit_embedding(X,y,4)
    q=rng.normal(size=(3,8))
    a=scores(q,m); b=scores(-q,m)
    for k in METHODS:
        require(np.allclose(a[k],-b[k],atol=1e-12,rtol=0),"Reverse sign test failed")
        require(np.array_equal(scores(np.zeros((1,8)),m)[k],np.zeros((1,4))),"Zero query test failed")
    lab=np.array([0,0,1]); v=np.array([[1.,0],[0,1],[0,1]])
    expected=normalize(np.array([[2,1],[0,1]]))
    require(np.allclose(weighted_consensus(v,lab,np.array([2,1,1]),2),expected),"Consensus test failed")
    require(np.array_equal(medians(v,lab,2),np.array([[.5,.5],[0,1]])),"Median test failed")
    print("SELF-TEST PASS — extraction orientations, compound aggregation, PCA/LDA, reversal sign and zero-score policy",flush=True)

def frozen(a,b):
    require(b.sha(a.b_script)==B_SHA,"08b script changed")
    require(b.sha(a.b_results/"run_info.json")==B_RUN_SHA,"08b full benchmark manifest changed")
    require(b.sha(a.cache/"run_info.json")==CACHE_SHA,"08b repaired cache manifest changed")
    a08=argparse.Namespace(
        network=ROOT/"03_results/network_benchmark",ranking=ROOT/"03_results/pooled_ranking_evaluation",
        features=ROOT/"02_experiments/pooled_proximity_full",pooled=ROOT/"02_experiments/pooled_reversal_overlap",
        degs=Path("work/degs_per_patient"),original=Path("scripts/03_lincs_reversal_cosine.py"),
        e_script=a.b_script.with_name("07e_pooled_ranking_evaluation.py"),
        gene_info=b.LINCS/"GSE92742_Broad_LINCS_gene_info_delta_landmark.txt.gz",
        sig_info=b.LINCS/"GSE92742_Broad_LINCS_sig_info.txt.gz",
        pert_info=b.LINCS/"GSE92742_Broad_LINCS_pert_info.txt.gz")
    f=b.load_frozen(a08)
    cm=b.read_json(a.cache/"run_info.json")
    require(cm["status"]=="PASS" and cm["script_sha256"]==B_SHA and cm["uncompressed_sha256"]==GCTX_SHA,"Cache provenance mismatch")
    require(f["hashes"]==cm["validation_input_sha256"],"Frozen inputs do not match 08b")
    for name,h in cm["output_sha256"].items():
        require(b.sha(a.cache/name)==h,f"08b cache hash mismatch: {name}")
    with np.load(a.cache/"compound_consensus.npz",allow_pickle=False) as z:
        D=z["consensus"]
        require(np.array_equal(z["genes"],f["genes"]) and np.array_equal(z["drugs"],f["names"]),"Cache axes differ")
    _,err=b.check_cosine(D,f)
    require(err<=b.COS_TOL,"Archived cosine parity failed")
    m=b.read_json(a.b_results/"run_info.json")
    require(m["status"]=="PASS" and m["n_patients"]==43 and m["cache_info_sha256"]==CACHE_SHA,"Wrong 08b result")
    for name,h in m["output_sha256"].items():
        require(b.sha(a.b_results/name)==h,f"08b result hash mismatch: {name}")
    s=pd.read_csv(a.cache/"signature_manifest.csv.gz",keep_default_na=False,dtype={"original_sig_id":str,"clean_sig_id":str,"drug":str})
    chosen=s.gctx_column_index.to_numpy(dtype=int)
    di=np.searchsorted(f["names"],s.drug.to_numpy())
    require(len(s)==29312 and np.all(np.diff(chosen)>0) and np.array_equal(f["names"][di],s.drug),"Signature manifest axis mismatch")
    require(s.original_sig_id.is_unique and np.array_equal(s.original_sig_id.map(b.clean_id),s.clean_sig_id),"Signature identifiers differ")
    expect=s.groupby("clean_sig_id").clean_sig_id.transform("size").to_numpy()
    require(np.array_equal(expect,s.historical_repeat_weight),"Historical repeat weights mismatch")
    return f,D,s,di,a08,m

def prepare_raw(a,b,f,D,s,di,a08):
    d=a.learned_cache
    d.mkdir(parents=True,exist_ok=True)
    raw=d/"reference_signatures.npy"
    info=d/"reference_info.json"
    source_manifest=b.sha(a.cache/"signature_manifest.csv.gz")
    if info.exists():
        h=b.read_json(info)
        require(h["status"]=="PASS" and h["script_sha256"]==b.sha(__file__) and h["source_manifest_sha256"]==source_manifest and h["gctx_sha256"]==GCTX_SHA,"Reference cache provenance mismatch")
        require(b.sha(raw)==h["reference_sha256"],"Reference cache hash mismatch")
        V=np.load(raw,allow_pickle=False)
    else:
        require(not raw.exists(),"Incomplete reference cache exists; inspect or choose fresh --learned-cache")
        require(a.gctx is not None and a.gctx.is_file(),"First run needs --gctx path to verified uncompressed WSL file")
        require(a.gctx.stat().st_size==23380287022,"Raw GCTX size mismatch")
        print("Hashing existing read-only GCTX:",a.gctx,flush=True)
        require(b.sha(a.gctx)==GCTX_SHA,"GCTX bytes differ from verified 08b source")
        import h5py
        start=time.time()
        with h5py.File(a.gctx,"r") as g:
            prefix="0/" if "0/META/ROW/id" in g else ""
            rr=b.decode_ids(g[prefix+"META/ROW/id"])
            cc=b.decode_ids(g[prefix+"META/COL/id"])
            ix,genes=b.map_axis(rr,pd.read_csv(a08.gene_info,sep="\t",low_memory=False))
            chosen=s.gctx_column_index.to_numpy(int)
            require(np.array_equal(rr,f["row_ids"]) and np.array_equal(genes,f["genes"]),"GCTX gene axis differs")
            require(len(cc)==473647 and np.array_equal(cc[chosen],s.original_sig_id),"GCTX physical signature IDs differ")
            ds=g[prefix+"DATA/0/matrix"]
            require(ds.shape in [(473647,12328),(12328,473647)],"Invalid GCTX shape")
            V=extract(ds,ix,chosen,ds.shape==(473647,12328))
        require(V.shape==(29312,977),"Reference extraction shape mismatch")
        R=weighted_consensus(V,di,s.historical_repeat_weight.to_numpy(float),len(f["names"]))
        err=float(np.max(np.abs(R-D)))
        _,ce=b.check_cosine(R,f)
        print(f"Consensus parity: {err:.3g}; archived cosine parity: {ce:.3g}",flush=True)
        require(err<=2e-6 and ce<=b.COS_TOL,"Extracted reference matrix fails 08b parity")
        tmp=raw.with_suffix(".tmp")
        with tmp.open("wb") as k: np.save(k,V,allow_pickle=False)
        os.replace(tmp,raw)
        h=dict(status="PASS",reference_sha256=b.sha(raw),source_manifest_sha256=source_manifest,
               gctx_sha256=GCTX_SHA,gctx=str(a.gctx),script_sha256=b.sha(__file__),
               max_consensus_error=err,max_cosine_error=ce,shape=list(V.shape),
               elapsed_seconds=time.time()-start)
        b.write_json(info,h)
    require(V.shape==(29312,977) and V.dtype==np.float32 and np.isfinite(V).all(),"Invalid cached signatures")
    print("Verified physical reference cache:",V.shape,flush=True)
    return V,h

def prepare_model(a,b,f,V,di):
    d=a.learned_cache
    path=d/"embedding.npz"; info=d/"embedding_info.json"
    raw_info_sha=b.sha(d/"reference_info.json")
    script_sha=b.sha(__file__)
    genes=np.asarray(f["genes"][f["common"]],dtype=str)
    names=np.asarray(f["names"],dtype=str)
    if info.exists():
        h=b.read_json(info)
        require(h["status"]=="PASS" and h["script_sha256"]==script_sha and h["reference_info_sha256"]==raw_info_sha and b.sha(path)==h["embedding_sha256"],"Model cache provenance mismatch")
        with np.load(path,allow_pickle=False) as z: m={k:z[k] for k in z.files}
        require(np.array_equal(m["genes"],genes) and np.array_equal(m["drugs"],names),"Embedding cache axes mismatch")
    else:
        require(not path.exists(),"Incomplete model cache exists; inspect or choose fresh --learned-cache")
        start=time.time()
        print("Fitting reference-only PCA/LDA (CPU; patient queries not used)",flush=True)
        with threadpool_limits(limits=a.threads):
            m=fit_embedding(V[:,f["common"]],di,len(names))
        m["genes"]=genes; m["drugs"]=names
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as k: np.savez_compressed(k,**m)
        os.replace(tmp,path)
        h=dict(status="PASS",script_sha256=script_sha,reference_info_sha256=raw_info_sha,
               embedding_sha256=b.sha(path),n_signatures=len(V),n_drugs=len(names),
               n_genes=len(genes),pca_variance_target=PCA_VARIANCE,
               variance_retained=float(m["variance"].sum()),n_pca=int(m["pca_axes"].shape[1]),
               n_lda=int(m["combined_axes"].shape[1]),lda_tol=LDA_TOL,
               n_singleton_drugs=int((m["counts"]==1).sum()),
               n_zero_pca_medians=int((np.linalg.norm(m["pca_medians"],axis=1)==0).sum()),
               n_zero_lda_medians=int((np.linalg.norm(m["lda_medians"],axis=1)==0).sum()),
               elapsed_seconds=time.time()-start,threads=a.threads,
               versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__))
        b.write_json(info,h)
    require(m["counts"].sum()==29312 and len(m["counts"])==10755,"Model class counts mismatch")
    print(json.dumps(h,indent=2),flush=True)
    return m,h

def evaluate(a,b,f,sc,idx,a08,binfo):
    out=a.out or ROOT/"03_results"/("learned_similarity_pilot" if a.pilot else "learned_similarity_benchmark")
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/"run_info.json").exists(),"Completed run already exists; use --out for a new run")
    frames=[pd.DataFrame(dict(patient=f["ids"][i],drug=f["names"],**{k:v[t] for k,v in sc.items()})) for t,i in enumerate(idx)]
    score_path=out/"learned_scores.parquet"
    pd.concat(frames,ignore_index=True).to_parquet(score_path,index=False)
    outputs=[score_path]
    inputs={"08b_run_info":b.sha(a.b_results/"run_info.json"),"08b_cache_info":b.sha(a.cache/"run_info.json"),
            "reference_info":b.sha(a.learned_cache/"reference_info.json"),"embedding_info":b.sha(a.learned_cache/"embedding_info.json")}
    if not a.pilot:
        e=load_module("step07e_metrics",a08.e_script)
        old=pd.read_csv(a.b_results/"per_patient.csv")
        require(len(old)==43*3*13 and not old.duplicated(["patient","endpoint","method"]).any(),"Invalid 08b per-patient grid")
        ri=f["ranking"]; eo={k.replace("\\","/"):v for k,v in ri["output_sha256"].items()}
        rows=[]
        for t,i in enumerate(idx):
            pid=f["ids"][i]
            for mode in ("shared","compat"):
                fn=f"predictions/{mode}_{pid}.parquet"; path=a08.ranking/fn
                f["pinned"](path,eo[fn]); pred=pd.read_parquet(path)
                j=np.searchsorted(f["names"],pred.drug.to_numpy())
                require(np.array_equal(f["names"][j],pred.drug) and np.array_equal(f["mapped"][j],pred.ppi_mapped),"Prediction axis/coverage mismatch")
                y=pred.label.to_numpy(int)
                if mode=="shared":
                    require(len(j)==10755 and y.sum()==17 and y[f["mapped"][j]].sum()==16,"Shared label mismatch")
                    endpoints=[("shared_all",np.ones(len(j),bool)),("shared_mapped",f["mapped"][j])]
                else:
                    require(len(j)==10 and f["mapped"][j].all(),"Compatibility universe mismatch")
                    endpoints=[("compat",np.ones(len(j),bool))]
                for ep,keep in endpoints:
                    check=old[(old.patient==pid)&(old.endpoint==ep)]
                    require(check.n_candidates.eq(keep.sum()).all() and check.n_positives.eq(y[keep].sum()).all(),"08b label count parity failed")
                    for k,v in sc.items():
                        met=e.metrics(y[keep],v[t,j][keep],f["names"][j][keep],mode=="shared")
                        rows.append(dict(patient=pid,endpoint=ep,method=k,**met))
        df=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
        require(len(df)==43*3*15 and not df.duplicated(["patient","endpoint","method"]).any(),"Incomplete result grid")
        require(df[df.endpoint.eq("compat")].groupby("method").auc.count().eq(28).all(),"Wrong compatibility sample count")
        summary=df.groupby(["endpoint","method"]).agg(n_patients=("patient","size"),n_evaluable=("auc","count"),
                    mean_auc=("auc","mean"),median_auc=("auc","median"),mean_ap=("ap","mean"),median_ap=("ap","median")).reset_index()
        for c in ("hit10","hit25","hit50","tie_expected_hit10","tie_expected_hit25","tie_expected_hit50"):
            summary=summary.merge(df.groupby(["endpoint","method"])[c].mean().rename(c).reset_index(),on=["endpoint","method"])
        comparisons=[]
        pairs=[(p,c) for p in ("proposed_individual_prior","proposed_individual_blend") for c in METHODS]+[(METHODS[0],METHODS[1])]
        for ep,g in df.groupby("endpoint"):
            piv=g.pivot(index="patient",columns="method",values="auc")
            for p,c in pairs:
                x=(piv[p]-piv[c]).dropna().to_numpy()
                comparisons.append(dict(endpoint=ep,method=p,comparator=c,n=len(x),mean_delta=float(x.mean()),
                    median_delta=float(np.median(x)),wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),
                    ties=int((abs(x)<=1e-12).sum()),
                    nominal_p=float(wilcoxon(x).pvalue) if np.any(x!=0) else np.nan))
        paired=pd.DataFrame(comparisons); paired["holm_exploratory"]=e.holm(paired.nominal_p)
        require(len(paired)==15,"Wrong comparison count")
        for name,t in (("per_patient.csv",df),("summary.csv",summary),("paired_comparisons.csv",paired)):
            t.to_csv(out/name,index=False); outputs.append(out/name)
        show=summary[summary.method.isin(list(METHODS)+["proposed_individual_prior","proposed_individual_blend","reversal_only"])]
        print(show[["endpoint","method","median_auc","mean_auc","mean_ap","hit25"]].to_string(index=False),flush=True)
    r=dict(status="PASS",scope="3-patient score-only pilot" if a.pilot else "43-patient matched learned-similarity benchmark",
           n_patients=len(idx),n_drugs=10755,n_genes=957,n_reference_signatures=29312,
           source="Wei et al., DrSim, doi:10.1016/j.gpb.2022.09.006 (adapted)",
           input_sha256=inputs,script_sha256=b.sha(__file__),command=sys.argv,limitations=LIMITS,
           output_sha256={p.name:b.sha(p) for p in outputs},
           versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    b.write_json(out/"run_info.json",r)
    print(json.dumps(r,indent=2),flush=True)
    print("CHECKS PASSED — "+("pilot only, no evaluation metrics" if a.pilot else "Step 08c full learned-similarity benchmark"),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--pilot",action="store_true");g.add_argument("--self-test",action="store_true")
    p.add_argument("--gctx",type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--cache",type=Path,default=ROOT/"08_cache/lincs_consensus_unicode")
    p.add_argument("--learned-cache",type=Path,default=ROOT/"08_cache/learned_similarity")
    p.add_argument("--b-script",type=Path,default=Path(__file__).with_name("08b_transcriptomic_benchmark.py"))
    p.add_argument("--b-results",type=Path,default=ROOT/"03_results/transcriptomic_benchmark")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    require(a.threads>0,"Invalid thread count")
    with threadpool_limits(limits=a.threads):self_test()
    if a.self_test:return
    b=load_module("step08b_frozen",a.b_script)
    f,D,s,di,a08,m=frozen(a,b)
    V,h=prepare_raw(a,b,f,D,s,di,a08)
    model,mh=prepare_model(a,b,f,V,di)
    idx=np.arange(3 if a.pilot else 43)
    with threadpool_limits(limits=a.threads):
        sc=scores(f["X"][idx][:,f["common"]],model)
    require(all(v.shape==(len(idx),10755) for v in sc.values()),"Scoring dimensions mismatch")
    evaluate(a,b,f,sc,idx,a08,m)

if __name__=="__main__":
    main()
