"""Reconstruct pooled LINCS reversal and target overlap without loading expression matrix.
IEEE JBHI-03838-2026. Run from project root after 07b v2.
The GCTX read touches only metadata; gzip may still require substantial decompression.
"""
import argparse
import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path("major_revision")
ORIGINAL_LINCS_SCRIPT_SHA_NORMALIZED="af4fd6e3bd0719039b2129226df48f72377e2a257a35de4312f2c9c6b676a871"

def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def text_id(x):
    return x.decode("utf-8") if isinstance(x,(bytes,np.bytes_)) else str(x)

def read_gctx_row_ids(path):
    try:
        import h5py
    except ImportError as e:
        raise RuntimeError("h5py is required to read local GCTX metadata. Install it in repurpose-revision and retry.") from e
    def extract(h):
        # GCTX v1.0 stores IDs on the metadata row axis, not the matrix.
        for k in ("0/META/ROW/id","META/ROW/id"):
            if k in h:
                return [text_id(v) for v in np.asarray(h[k]).ravel()]
        raise RuntimeError("GCTX ROW/id metadata not found")
    if path.name.lower().endswith(".gz"):
        with gzip.open(path,"rb") as f:
            with h5py.File(f,"r") as h: return extract(h)
    with h5py.File(path,"r") as h: return extract(h)

def mapped_gene_axis(ids,gi):
    # Reproduce 03_lincs_reversal_cosine.py mapping, including first duplicate.
    gl={c.lower():c for c in gi}
    symbol=gl.get("pr_gene_symbol") or gl.get("gene_symbol")
    require(symbol is not None,"Missing landmark symbol column")
    if pd.Series(ids,dtype=str).str.contains(r"[A-Za-z]").mean()>0.9:
        raise RuntimeError("Unexpected symbol-indexed GCTX; original row mapping requires manual inspection")
    cols=[gl[k] for k in ("rid","pr_id","pr_gene_id","gene_id","feature_id","id") if k in gl]
    idset=set(ids)
    require(bool(cols),"Missing gene identifier column")
    overlaps={c:len(idset & set(gi[c].astype(str))) for c in cols}
    best=max(cols,key=lambda c:overlaps[c])
    require(overlaps[best]>0,"No GCTX-landmark ID overlap")
    key_to_sym=gi.dropna(subset=[best,symbol]).drop_duplicates(subset=[best]).set_index(best)[symbol].astype(str).to_dict()
    axis=list(dict.fromkeys(key_to_sym[x] for x in ids if x in key_to_sym))
    return axis,best,overlaps

def exact_pooled_reversal(x, r, donors):
    """x genes x patient, r patients x drugs; donor indexes are unique."""
    donors=np.asarray(donors,dtype=int)
    require(len(donors)>0 and len(set(donors))==len(donors),"Invalid donors")
    n=np.linalg.norm(x[:,donors],axis=0)
    denom=np.linalg.norm(x[:,donors].sum(axis=1))
    require(np.isfinite(n).all() and (n>0).all() and np.isfinite(denom) and denom>0,"Zero/nonfinite signature norm")
    return (n@r[donors,:])/denom

def ranks_module(x):
    return set(x.nlargest(150).index)|set(x.nsmallest(150).index)

def read_gene_matrix(path):
    x=pd.read_csv(path,sep="\t",index_col=0,keep_default_na=False).apply(pd.to_numeric,errors="raise")
    require(x.index.is_unique and x.columns.is_unique and np.isfinite(x.to_numpy()).all(),"Invalid signature matrix")
    return x

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--prepared",type=Path,default=ROOT/"02_experiments/pooled_signatures")
    p.add_argument("--features",type=Path,default=ROOT/"02_experiments/proximity_full_benchmark")
    p.add_argument("--degs",type=Path,default=Path("work/degs_per_patient"))
    p.add_argument("--targets",type=Path,default=Path("data/drug_targets.tsv"))
    p.add_argument("--cache",type=Path,default=ROOT/"08_cache/ppi_lcc")
    p.add_argument("--labels",type=Path,default=ROOT/"03_results/clinical_labels/fold_labels.csv.gz")
    p.add_argument("--gene-info",type=Path,default=Path("data/lincs/GSE92742_Broad_LINCS_gene_info_delta_landmark.txt.gz"))
    p.add_argument("--lincs-script",type=Path,default=Path("scripts/03_lincs_reversal_cosine.py"))
    p.add_argument("--gctx",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"02_experiments/pooled_reversal_overlap")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    require(not (a.out/"run_info.json").exists(),"Completed output exists; choose a fresh --out")
    info=json.loads((a.prepared/"run_info.json").read_text())
    require(info["status"]=="PASS" and info["n_pooled"]==86 and info["n_patients"]==43,"07b failed or incomplete")
    require(info["exact_fdr_count_matches"]==43 and info["max_abs_linear_difference_error"]<1e-8,"07b signature audit failed")
    known={k.replace("\\","/").split("/")[-1]:v for k,v in info["input_sha256"].items()}
    inp={}
    def check(f):
        dg=sha(f);inp[str(f)]=dg
        require(f.name in known and known[f.name]==dg,f"07b input hash mismatch: {f}")
    for f in (a.targets,a.labels,a.cache/"allnodes.npy",a.cache/"nodes.npy",a.gene_info):
        check(f)
    original_lincs_code=a.lincs_script.read_bytes()
    require(hashlib.sha256(original_lincs_code.replace(b"\r\n",b"\n")).hexdigest()==ORIGINAL_LINCS_SCRIPT_SHA_NORMALIZED,
            "Historical LINCS mapping script differs from the archived script; inspect before scoring")
    inp[str(a.lincs_script)]=sha(a.lincs_script)
    if a.gctx is None:
        choices=[q for q in sorted(Path("data/lincs").glob("*Level5*.gctx*")) if q.is_file()]
        require(bool(choices),"No local Level5 GCTX found; supply --gctx")
        uncompressed=[q for q in choices if q.suffix.lower()==".gctx"]
        require(len(uncompressed)<=1 and (bool(uncompressed) or len(choices)==1),"Ambiguous GCTX; supply --gctx explicitly")
        a.gctx=uncompressed[0] if uncompressed else choices[0]
    require(a.gctx.is_file(),f"Missing GCTX: {a.gctx}")
    # Persist raw row IDs before attempting gene mapping; this prevents repeated
    # large gzip metadata scans when a downstream check fails.
    start=time.time()
    ap=a.prepared/"landmark_annotation.tsv"
    # Historical loader inferred dtypes first, then converted selected columns
    # to strings. Reading the original pinned annotation reproduces that behavior.
    gi_raw=pd.read_csv(a.gene_info,sep="\t",low_memory=False)
    gl={c.lower():c for c in gi_raw.columns}
    symbol=gl.get("pr_gene_symbol") or gl.get("gene_symbol")
    require(symbol is not None,"Missing original landmark symbol column")
    key_cols=[gl[k] for k in ("rid","pr_id","pr_gene_id","gene_id","feature_id","id") if k in gl]
    gi=gi_raw[[symbol]+key_cols].copy()
    for col in gi.columns: gi[col]=gi[col].astype(str)
    require(len(gi)==978 and gi[symbol].nunique()==978,"Unexpected landmark annotation size")
    prepared_gi=pd.read_csv(ap,sep="\t",dtype=str,keep_default_na=False)
    require(prepared_gi.shape[0]==978 and set(prepared_gi[symbol])==set(gi[symbol]),"07b landmark annotation disagreement")
    source=dict(path=str(a.gctx.resolve()),size_bytes=a.gctx.stat().st_size,mtime_ns=a.gctx.stat().st_mtime_ns)
    if a.gctx.name.lower().endswith(".gz"):
        published=[q for q in info.get("available_level5",[]) if q["path"].replace("\\","/").split("/")[-1]==a.gctx.name]
        require(len(published)==1 and published[0]["size_bytes"]==source["size_bytes"],"Compressed GCTX size/name differs from 07b provenance")
    ids_path=a.out/"gctx_row_ids.tsv"
    row_meta=a.out/"row_metadata_cache.json"
    axis_path=a.out/"mapped_lincs_axis.tsv"
    axis_meta=a.out/"axis_audit.json"
    if row_meta.exists():
        m=json.loads(row_meta.read_text())
        require(m["source"]==source and m["row_id_sha256"]==sha(ids_path),"Cached raw GCTX metadata provenance mismatch")
        rows=pd.read_csv(ids_path,sep="\t",dtype=str,keep_default_na=False).row_id.tolist()
        print("Reusing validated GCTX row-ID cache.",flush=True)
    else:
        print("Reading GCTX ROW/id only:",a.gctx,flush=True)
        print("Compressed HDF5 may need several sequential decompression passes; no matrix or large disk copy is created.",flush=True)
        rows=read_gctx_row_ids(a.gctx)
        require(len(rows)==12328 and len(set(rows))==12328,"Unexpected Level5 row IDs")
        pd.DataFrame({"row_id":rows}).to_csv(ids_path,sep="\t",index=False)
        row_meta.write_text(json.dumps(dict(source=source,row_id_sha256=sha(ids_path),n_rows=len(rows)),indent=2))
    require(len(rows)==12328 and len(set(rows))==12328,"Unexpected Level5 row IDs")
    axis,chosen,overlaps=mapped_gene_axis(rows,gi)
    declared=set(gi[symbol])
    missing=sorted(declared-set(axis))
    require(set(axis)<=declared and len(axis)==len(set(axis)),"Invalid mapped landmark subset")
    require(len(axis)+len(missing)==978,"Landmark accounting mismatch")
    pd.DataFrame({"gene":axis}).to_csv(axis_path,sep="\t",index=False)
    absent=gi[gi[symbol].isin(missing)][[symbol]+key_cols]
    absent.to_csv(a.out/"unmapped_landmarks.tsv",sep="\t",index=False)
    axis_meta.write_text(json.dumps(dict(source=source,annotation_sha256=sha(a.gene_info),prepared_annotation_sha256=sha(ap),
                         row_id_sha256=sha(ids_path),axis_sha256=sha(axis_path),n_rows=len(rows),
                         n_annotation_symbols=len(declared),n_symbols=len(axis),n_unmapped=len(missing),
                         unmapped_symbols=missing,mapping_column=chosen,mapping_overlap=overlaps),indent=2))
    print("Actual mapped landmark symbols:",len(axis),"of 978; missing:",missing,flush=True)
    print("Mapping ID-column overlaps:",overlaps,"metadata elapsed seconds:",round(time.time()-start,2),flush=True)
    # Fail conservatively on a grossly unexpected mapping, after saving diagnostics.
    require(len(axis)>=900,"Fewer than 900 landmark genes mapped; inspect axis_audit.json before scoring")
    files=[a.prepared/n for n in ("run_info.json","individual_linear_signatures.tsv.gz","pooled_linear_signatures.tsv.gz","pool_manifest.csv","pooled_modules.csv.gz","landmark_annotation.tsv")]
    inp.update({str(f):sha(f) for f in files})
    original=read_gene_matrix(files[1]); pooled=read_gene_matrix(files[2])
    require(original.shape==(13099,43) and pooled.shape==(13099,86) and original.index.equals(pooled.index),"Unexpected 07b matrices")
    ids=original.columns.tolist()
    geo_overlap=len(set(axis)&set(original.index))
    declared_geo_overlap=len(declared&set(original.index))
    require(declared_geo_overlap==958,"Unexpected nominal annotation-GEO overlap")
    require(geo_overlap==declared_geo_overlap-len(set(missing)&set(original.index)),"Mapped GEO overlap accounting mismatch")
    print("Actual mapped LINCS-GEO overlap:",geo_overlap,flush=True)
    projected=original.reindex(axis).fillna(0).to_numpy(float)
    manifest=pd.read_csv(files[3],keep_default_na=False)
    module_rows=pd.read_csv(files[4],keep_default_na=False,dtype={"gene":str})
    require(len(manifest)==86 and manifest.profile.is_unique and set(manifest.profile)==set(pooled.columns),"Invalid pooled manifest")
    require(len(module_rows)==86*300 and not module_rows.duplicated(["profile","gene"]).any(),"Invalid pooled module table")
    # Independently verify outer-fold subgroup membership; never follow unverified manifest membership.
    labels=pd.read_csv(a.labels,keep_default_na=False)
    ol=labels[labels.inner_patient.eq("")].drop_duplicates(["outer_patient","patient_id","group_proxy","role"])
    require(len(ol)==43*43,"Unexpected outer proxy labels")
    t=pd.read_csv(a.targets,sep="\t",dtype=str,keep_default_na=False)
    require(set(["drug","target"])<=set(t.columns),"Missing target columns")
    t=t[t.drug.ne("")&t.target.ne("")]
    allnodes=set(np.load(a.cache/"allnodes.npy",allow_pickle=False))
    lcc=set(np.load(a.cache/"nodes.npy",allow_pickle=False))
    require(len(allnodes)==10736 and len(lcc)==9823,"Graph cache mismatch")
    targets=t.groupby("drug").target.agg(set).to_dict()
    # Restore original patient vectors and historical module selection directly from archived DEGs.
    # Check all saved overlap scores against target mapping before constructing pooled ones.
    names=None; R=[]; mapped=None; existing_checks=[]
    for pid in ids:
        f=a.degs/f"DEGs_{pid}.tsv";check(f)
        d=pd.read_csv(f,sep="\t",keep_default_na=False)
        col={c.lower():c for c in d}
        x=d.set_index(col["gene"])[col["logfc"]].astype(float)
        require(len(x)==13099 and x.index.is_unique and set(x.index)==set(original.index),"Invalid original DEG")
        require(np.allclose(x.reindex(original.index),original[pid],rtol=1e-12,atol=1e-9),"Original signature differs from 07b")
        module=ranks_module(x)
        require(len(module)==300,"Unexpected patient module size")
        f=a.features/f"features_{pid}.parquet";check(f)
        frame=pd.read_parquet(f).set_index("drug").sort_index()
        require(len(frame)==10755 and frame.index.is_unique,"Invalid corrected feature table")
        if names is None:
            names=frame.index.tolist()
            mapped=np.array([bool(targets.get(n,set())&lcc) for n in names])
            require(mapped.sum()==884,"Unexpected PPI-mapped universe")
            target_sets=[targets.get(n,set())&allnodes for n in names]
            counts=np.array([len(b) for b in target_sets],dtype=int)
        require(frame.index.tolist()==names and np.array_equal(frame.prox_z.notna().to_numpy(),mapped),"Candidate coverage differs")
        inter=np.array([len(module&b) for b in target_sets],dtype=int)
        j=inter/(len(module)+counts-inter)
        require(np.array_equal(inter,frame.overlap_count.to_numpy()) and np.array_equal(counts,frame.n_targets_hit.to_numpy()),f"Historical target overlap/count mismatch {pid}")
        diff=float(np.max(np.abs(j-frame.jaccard.to_numpy())))
        require(diff<1e-7,f"Historical Jaccard mismatch {pid}: {diff}")
        R.append(frame.reversal_score.to_numpy(float))
        existing_checks.append(dict(patient=pid,max_jaccard_delta=diff,targets_mapped=int(mapped.sum()),signature_norm=float(np.linalg.norm(projected[:,ids.index(pid)]))))
    R=np.stack(R)
    require(np.isfinite(R).all() and np.max(np.abs(R))<=1+1e-8,"Invalid saved reversal scores")
    pd.DataFrame(existing_checks).to_csv(a.out/"individual_overlap_checks.csv",index=False)
    records=[]
    for row in manifest.itertuples(index=False):
        scope=row.scope;pid=row.held_out_patient
        f=ol[ol.outer_patient.eq(pid)]
        train=f[f.role.eq("train")];test=f[f.role.eq("test")]
        require(len(train)==42 and len(test)==1 and test.patient_id.iloc[0]==pid and pid not in set(train.patient_id),"LOPO mismatch")
        group=test.group_proxy.iloc[0]
        require(row.group_proxy==group and scope in ("cohort","subgroup"),"Pool scope/group mismatch")
        donors=sorted(train.patient_id if scope=="cohort" else train.loc[train.group_proxy.eq(group),"patient_id"])
        require(donors==row.donors.split(";") and len(donors)==row.n_donors and pid not in donors,"Invalid manifest donor set")
        v=pooled[row.profile]
        require(np.allclose(v,original[donors].mean(axis=1),rtol=1e-12,atol=1e-9),"Pooled mean mismatch")
        mod=ranks_module(v.sort_index())
        require(mod==set(module_rows.loc[module_rows.profile.eq(row.profile),"gene"]) and len(mod)==300,"Pooled module mismatch")
        require(len(mod&lcc)==row.module_lcc and len(mod&allnodes)==row.module_graph,"Pool graph counts differ")
        idx=[ids.index(i) for i in donors]
        rev=exact_pooled_reversal(projected,R,idx)
        # Confirm pooled projected vector from 07b matches donor sum.
        direct=pooled[row.profile].reindex(axis).fillna(0).to_numpy(float)
        require(np.allclose(direct,projected[:,idx].mean(axis=1),rtol=1e-12,atol=1e-9),"Pooled aligned vector mismatch")
        require(np.isfinite(rev).all() and np.max(np.abs(rev))<=1+1e-7,"Pooled cosine outside theoretical bounds")
        inter=np.array([len(mod&b) for b in target_sets],dtype=int)
        jac=inter/(len(mod)+counts-inter)
        weighted=np.array([sum(abs(v[g]) for g in mod&b) for b in target_sets])
        df=pd.DataFrame(dict(drug=names,reversal_score=rev,overlap_count=inter,jaccard=jac,
                             weighted_overlap=weighted,n_targets_hit=counts,n_deg_module=len(mod)))
        dest=a.out/f"features_{row.profile}.parquet"
        df.to_parquet(dest,index=False)
        records.append(dict(profile=row.profile,held_out_patient=pid,scope=scope,n_donors=len(donors),
                            aligned_norm=float(np.linalg.norm(direct)),min_reversal=float(rev.min()),max_reversal=float(rev.max()),
                            nonzero_overlap=int((inter>0).sum()),feature_sha256=sha(dest)))
        print("pooled",row.profile,len(donors),flush=True)
    pd.DataFrame(records).to_csv(a.out/"profile_checks.csv",index=False)
    require(len(records)==86,"Missing pooled profiles")
    result=dict(status="PASS",scope="Pooled reversal and target-overlap reconstruction only; network proximity not yet computed",
                n_profiles=86,n_candidates=10755,axis_size=len(axis),nominal_landmark_count=978,unmapped_landmarks=missing,geo_overlap=geo_overlap,nominal_geo_overlap=declared_geo_overlap,source_gctx=dict(path=str(a.gctx),size_bytes=a.gctx.stat().st_size,mtime_ns=a.gctx.stat().st_mtime_ns),
                mapping_column=chosen,mapping_overlap=overlaps,row_id_sha256=sha(ids_path),axis_sha256=sha(axis_path),
                maximum_original_jaccard_difference=max(q["max_jaccard_delta"] for q in existing_checks),
                inputs_sha256=inp,script_sha256=sha(Path(__file__)),command=sys.argv,
                versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
                limitations=["Cosine scores are reconstructed algebraically from archived scores, not a fresh drug matrix computation. This is exact conditional on the audited common axis and the original normalized drug profiles.",
                             "GCTX metadata were read, not the perturbation matrix; whole-file byte identity with the historical source is not established. Nominal annotation size and actual mapped axis are reported separately.",
                             "Matched historical preprocessing retained. No subtype response or clinical effectiveness claims."])
    (a.out/"run_info.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="inputs_sha256"},indent=2))
    print("CHECKS PASSED — 86 pooled reversal and overlap tables created.")
if __name__=="__main__": main()
