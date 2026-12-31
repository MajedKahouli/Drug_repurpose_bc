"""JBHI-03838-2026: lock platform-specific paired contrasts, no drug scoring.
Run from repository root with repurpose-revision.
Creates separate development and external signature files. No model fitting,
reference labels, new cross-patient learned preprocessing or external metrics.
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("major_revision/09_external")
PINS={
    "qc/run_info.json":"fec909cdecbd512395afdd51d77a680216e465f05961f672230c1116dc16cf0b",
    "qc/structural_qc_review.json":"d4522749f7ca9a1743a913a9fd8ea59256a8972b9b0f4603c2da06fea7233f1b",
}
# V2: use the original local matrix explicitly confirmed by the successful 07b
# provenance receipt. The earlier diagnostic recorded a different byte hash.
DEV_EXPR="8a05741f99ddc2a7e203b63201b27b980cfa9645070f895878992b88a4c8dbb4"
DEV_07B_SCRIPT="e7ba1fe321ed262e576963dae3707926544dea687270ac90e0c8914b2c52cd7e"
DEV_SAMPLES="4385702ae6c7739e4c026dde4e73cef059e5f922e1a0c9b8842dc59386753df1"
GEO_PLATFORMS={"GSE70905":"GPL4133","GSE70947":"GPL13607"}
EXPECTED={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109}
SOURCES={
    "GSE15852":{"url":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM398074","provider":"MAS 5.0 / GCOS 2.0, linear signal","contrast":"log2(tumor)-log2(normal) on positive archived collapsed signals"},
    "GSE70905":{"url":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1821576","provider":"log2 quantile-normalized signal, scan-date ComBat","contrast":"median across same-probe finite tumor-minus-normal log2 differences"},
    "GSE70947":{"url":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1823992","provider":"log2 quantile-normalized signal","contrast":"median across same-probe finite tumor-minus-normal log2 differences"},
    "TCGA-BRCA":{"provider":"GENCODE v36, GDC STAR unstranded TPM","contrast":"log2(TPM_tumor+1)-log2(TPM_normal+1); fixed 1 TPM pseudocount, no additional filtering"},
}
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def read(p):return pd.read_csv(p,sep="\t",dtype=str,keep_default_na=False)
def js(p):return json.loads(p.read_text(encoding="utf-8"))
def check(p,h):
    require(p.is_file() and sha(p)==h,f"Frozen input hash mismatch: {p}")
def collapse_delta(genes,t,n,axis):
    """Median of same-probe paired differences, not separately collapsed levels."""
    ok=(genes!="") & np.isfinite(t) & np.isfinite(n)
    d=pd.Series(t[ok]-n[ok],index=genes[ok]).groupby(level=0,sort=False).median()
    return d.reindex(axis).to_numpy(float)
def module(d,axis,k=150):
    # Sort by contrast, then symbol; take opposite disjoint tails.
    i=np.flatnonzero(np.isfinite(d))
    require(len(i)>=2*k,"Not enough measured genes for fixed-size module")
    order=i[np.lexsort((axis[i],d[i]))]
    m=np.zeros(len(axis),dtype=np.int8)
    m[order[:k]]=-1;m[order[-k:]]=1
    return m
def profile_qc(d,m,land,lcc):
    observed=np.isfinite(d)
    require(not np.isinf(d).any(),"Infinite contrast")
    require(np.count_nonzero(m)==300 and not (m[~observed]!=0).any(),"Invalid module")
    require(np.linalg.norm(d[observed&land])>0,"Zero or empty LINCS query")
    require(np.any((m!=0)&lcc),"Empty network module")
    return dict(n_original_genes=int(observed.sum()),n_original_lincs_landmarks=int((observed&land).sum()),
        n_original_ppi_lcc_genes=int((observed&lcc).sum()),n_module=300,n_module_lcc=int(((m!=0)&lcc).sum()),
        n_positive=int((d>0).sum()),n_negative=int((d<0).sum()),n_zero=int((d==0).sum()),
        n_low_tail_nonnegative=int(((m==-1)&(d>=0)).sum()),n_high_tail_nonpositive=int(((m==1)&(d<=0)).sum()))
def save(p,**kw):
    require(all(np.asarray(v).dtype.kind!="O" for v in kw.values()),"Unsafe NPZ object axis")
    np.savez_compressed(p,**kw)
    with np.load(p,allow_pickle=False) as z:
        for k,v in kw.items():
            a=np.asarray(v)
            require(np.array_equal(z[k],a,equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(z[k],a),f"NPZ roundtrip failure: {k}")
def self_test():
    a=np.array(["A","B","C","D"])
    g=np.array(["A","A","B","B","C","D",""])
    t=np.array([5.,9,2,6,np.nan,0,5]);n=np.array([3.,3,np.nan,1,4,0,1])
    d=collapse_delta(g,t,n,a)
    require(np.allclose(d,[4,5,np.nan,0],equal_nan=True),"Paired probe median or missing policy failed")
    m=module(d,a,1);require(np.array_equal(m,[0,1,0,-1]),"Module tails failed")
    require(np.array_equal(module(np.zeros(4),a,2),[-1,-1,1,1]),"Tie rule failed")
    require(np.array_equal(np.log2(np.array([0.,1.,3.])+1),[0,1,2]),"TPM test failed")
    print("SELF-TEST PASS — same-probe pairing, median, missing values, deterministic disjoint tails and TPM zeros")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--qc",type=Path,default=ROOT/"03_expression_qc")
    ap.add_argument("--eligibility",type=Path,default=ROOT/"02_eligibility_final")
    ap.add_argument("--expr",type=Path,default=Path("data/geo/gse15852/expr_gene_level.tsv"))
    ap.add_argument("--samples",type=Path,default=Path("data/geo/gse15852/sample_sheet_fixed.csv"))
    ap.add_argument("--development-receipt",type=Path,default=Path("major_revision/02_experiments/pooled_signatures/run_info.json"))
    ap.add_argument("--out",type=Path,default=ROOT/"04_harmonized_signatures")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    require(not a.out.exists() or not any(a.out.iterdir()),"Output folder not empty; use a fresh --out")
    for file,h in PINS.items():check(a.qc/file,h)
    r=js(a.qc/"qc/run_info.json");review=js(a.qc/"qc/structural_qc_review.json")
    require(review["status"]=="FULL_STRUCTURAL_QC_REVIEWED" and review["matrix_bytes_verified"] and not r["errors"] and review["automated_qc_flags"]==0,"Full reviewed QC required")
    for file,h in r["output_sha256"].items():check(a.qc/file,h)
    check(a.eligibility/"run_info.json",r["source_eligibility_receipt_sha256"])
    elig=js(a.eligibility/"run_info.json")
    for file,h in elig["output_sha256"].items():check(a.eligibility/file,h)
    check(a.expr,DEV_EXPR);check(a.samples,DEV_SAMPLES)
    # Check against the earlier successful, all-patient linear contrast audit.
    dev_receipt=js(a.development_receipt)
    require(dev_receipt["status"]=="PASS" and dev_receipt["n_patients"]==43
            and dev_receipt["n_genes"]==13099
            and dev_receipt["script_sha256"]==DEV_07B_SCRIPT
            and float(dev_receipt["max_abs_linear_difference_error"])<=1e-8
            and int(dev_receipt["exact_fdr_count_matches"])==43
            and int(dev_receipt["independent_bh_count_matches"])==43,
            "Development receipt is not the successful Step 07b audit")
    for name,h in [("expr_gene_level.tsv",DEV_EXPR),("sample_sheet_fixed.csv",DEV_SAMPLES)]:
        matches=[v for k,v in dev_receipt["input_sha256"].items() if k.replace(chr(92),"/").split("/")[-1]==name]
        require(matches==[h],f"Step 07b receipt hash mismatch: {name}")
    print("Development matrix and sample sheet agree with successful Step 07b provenance",flush=True)
    uni=read(a.eligibility/"frozen_gene_universe.tsv")
    require(uni.gene.is_unique,"Duplicate reference genes")
    u=uni[uni.original_gene=="True"].sort_values("gene")
    axis=u.gene.to_numpy(dtype=str);land=u.lincs_gene.eq("True").to_numpy();lcc=u.ppi_lcc_gene.eq("True").to_numpy()
    require(len(axis)==13098 and int(land.sum())==957 and int(lcc.sum())==7447,"Reference universe mismatch")
    p=read(a.eligibility/"eligible_pairs.tsv")
    q=read(a.qc/"qc/pair_qc.tsv")
    keys=["cohort","patient_id","tumor_sample","normal_sample"]
    require(p.groupby("cohort").size().to_dict()==EXPECTED and p.patient_id.is_unique and q.patient_id.is_unique and set(p[keys].itertuples(index=False,name=None))==set(q[keys].itertuples(index=False,name=None)),"External pairs differ from QC")
    q=q.set_index(["cohort","patient_id"])
    X=pd.read_csv(a.expr,sep="\t",index_col=0,keep_default_na=False)
    require(X.shape==(13099,86) and X.index.is_unique and set(X.index)==set(axis)|{"nan"} and X.columns.is_unique,"Development axes mismatch")
    X=X.loc[axis].apply(pd.to_numeric,errors="raise")
    require(np.isfinite(X.to_numpy()).all() and (X.to_numpy()>0).all(),"Development signals not positive finite")
    s=pd.read_csv(a.samples,dtype=str);s["condition"]=s.condition.str.lower().str.strip()
    require(len(s)==86 and s.sample_id.is_unique and set(s.sample_id)==set(X.columns),"Development sample mismatch")
    dev=s.pivot(index="patient_id",columns="condition",values="sample_id").sort_index()
    require(dev.shape==(43,2) and dev.notna().all().all() and set(dev.columns)=={"tumor","normal"},"Development pair mismatch")
    ids=[];D=[];M=[];L=[];LM=[];dq=[]
    for pid,row in dev.iterrows():
        t=X[row.tumor].to_numpy(float);n=X[row.normal].to_numpy(float)
        d=np.log2(t)-np.log2(n);l=t-n;m=module(d,axis);ml=module(l,axis)
        ids.append(pid);D.append(d);M.append(m);L.append(l);LM.append(ml)
        dq.append(dict(cohort="GSE15852",patient_id=pid,tumor_sample=row.tumor,normal_sample=row.normal,
            **profile_qc(d,m,land,lcc),linear_module_overlap=int(np.count_nonzero((m!=0)&(ml!=0))),
            linear_module_lcc=int(np.count_nonzero((ml!=0)&lcc)),
            linear_log_landmark_cosine=float(l[land]@d[land]/(np.linalg.norm(l[land])*np.linalg.norm(d[land])))))
    # All inputs and coverage fixed; no reference label columns are used.
    extids=[];extcoh=[];E=[];EM=[];eq=[]
    for cohort in EXPECTED:
        pp=p[p.cohort==cohort].sort_values("patient_id")
        is_geo=cohort in GEO_PLATFORMS
        name=cohort+"_provider_probe_values.npz" if is_geo else "TCGA_BRCA_provider_TPM_counts.npz"
        with np.load(a.qc/"matrices"/name,allow_pickle=False) as z:
            samples=z["sample_ids"].astype(str)
            if is_geo:
                probes=z["row_ids"].astype(str);raw=z["values"].astype(float)
                require(len(set(probes))==len(probes),"Duplicate matrix probe IDs")
                mp=read(a.eligibility/f"{GEO_PLATFORMS[cohort]}_probe_gene_map.tsv")
                require(mp.probe_id.is_unique,"Duplicate mapping probe IDs")
                genes=mp.set_index("probe_id").gene.reindex(probes).fillna("").to_numpy(dtype=str)
            else:
                genes=z["gene_symbols"].astype(str);raw=z["tpm_unstranded"].astype(float)
                require(len(set(genes))==len(genes) and np.isfinite(raw).all() and (raw>=0).all(),"TCGA axes/TPM invalid")
                raw=np.log2(raw+1)
        require(raw.shape==(len(genes),len(samples)) and not np.isinf(raw).any() and len(set(samples))==len(samples) and set(samples)==set(pp.tumor_sample)|set(pp.normal_sample),"External matrix axis mismatch")
        idx={s:i for i,s in enumerate(samples)}
        for row in pp.itertuples():
            t=raw[:,idx[row.tumor_sample]];n=raw[:,idx[row.normal_sample]]
            d=collapse_delta(genes,t,n,axis) if is_geo else pd.Series(t-n,index=genes).reindex(axis).to_numpy(float)
            m=module(d,axis);qc=profile_qc(d,m,land,lcc)
            for key in ("n_original_genes","n_original_lincs_landmarks","n_original_ppi_lcc_genes"):
                require(qc[key]==int(q.loc[(cohort,row.patient_id),key]),f"09c measured coverage mismatch: {cohort}/{row.patient_id}/{key}")
            extids.append(row.patient_id);extcoh.append(cohort);E.append(d);EM.append(m)
            eq.append(dict(cohort=cohort,patient_id=row.patient_id,tumor_sample=row.tumor_sample,normal_sample=row.normal_sample,**qc))
        print(cohort,len(pp),"signatures; all match QC coverage",flush=True)
    require(len(E)==303,"External signature count mismatch")
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/"development_signatures.npz",genes=axis,patient_ids=np.asarray(ids,dtype=str),
         delta_log2=np.array(D),delta_linear=np.array(L),module_log2=np.array(M),module_linear=np.array(LM),is_lincs=land,is_ppi_lcc=lcc)
    save(a.out/"external_signatures.npz",genes=axis,patient_ids=np.asarray(extids,dtype=str),cohorts=np.asarray(extcoh,dtype=str),
         delta_log2=np.array(E),module_log2=np.array(EM),is_lincs=land,is_ppi_lcc=lcc)
    pd.DataFrame(dq).to_csv(a.out/"development_qc.tsv",sep="\t",index=False)
    df=pd.DataFrame(eq);df.to_csv(a.out/"external_qc.tsv",sep="\t",index=False)
    policy={
        "reference_axis":"13098 biological original genes; literal nan excluded only from new harmonized branch",
        "cosine_next_step":"Use observed common LINCS genes per pair, renormalize both vectors on identical subset; do not treat missing genes as zero. No external scores in 09d.",
        "disease_module":"150 lowest and 150 highest finite contrasts, disjoint tails sorted by contrast then exact gene symbol; ties deterministic; no p-value or inferred significance",
        "target_overlap_next_step":"Retain the historical Jaccard definition: fixed graph-mapped drug target set versus the observed disease module; use identical definition in development and external scoring and disclose incomplete expression coverage.",
        "cohort_fitting":"No new external fitted normalization, pooling, probe selection by cohort variability or label usage. Historical development preprocessing and previously published provider GEO preprocessing retained.",
        "evaluation":"Assess harmonized branch on development first; freeze scoring and any model choices before external ranking evaluation. Historical linear branch stays untouched.",
        "missing":"NaN for unavailable gene pairs, measured zero remains finite (TCGA zeros retained). Same-probe complete-pair median; do not impute.",
    }
    (a.out/"harmonization_policy.json").write_text(json.dumps({"sources":SOURCES,"policy":policy},indent=2)+"\n",encoding="utf-8")
    metrics=["n_original_genes","n_original_lincs_landmarks","n_module_lcc","n_low_tail_nonnegative","n_high_tail_nonpositive"]
    summary={c:{key:{"min":float(f[key].min()),"median":float(f[key].median()),"max":float(f[key].max())} for key in metrics} for c,f in df.groupby("cohort")}
    receipt=dict(status="PASS_SIGNATURES_ONLY",scope="No drug scoring, labels, fit or external performance",n_development=43,n_external=303,
        data_sources=SOURCES,policy=policy,development_median_module_overlap=float(pd.DataFrame(dq).linear_module_overlap.median()),development_median_linear_log_cosine=float(pd.DataFrame(dq).linear_log_landmark_cosine.median()),
        external_summary=summary,source_qc_sha256=PINS,eligibility_receipt_sha256=r["source_eligibility_receipt_sha256"],
        development_expr_sha256=DEV_EXPR,development_samples_sha256=DEV_SAMPLES,
        development_receipt_sha256=sha(a.development_receipt),development_07b_script_sha256=DEV_07B_SCRIPT,
        provenance_note="V2 pins the Step 07b verified original matrix, not the different byte hash from the independent scale diagnostic. Scientific computations unchanged.",
        script_sha256=sha(Path(__file__)),command=sys.argv,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        output_sha256={p.name:sha(p) for p in a.out.iterdir() if p.is_file()})
    (a.out/"run_info.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(receipt,indent=2));print("CHECKS PASSED — 43 development and 303 external paired signatures; NO rankings")
if __name__=="__main__":main()
