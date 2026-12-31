#!/usr/bin/env python3
"""Step 09c: acquire audited external expression data and conduct structural QC.

Pilot: all 194 eligible GEO pairs plus the first three sorted TCGA pairs.
Full: all 303 metadata-eligible pairs. Shared file-level cache, SHA/MD5 checks.
No differential expression, scale conversion, imputation, ranking or label evaluation.
"""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("major_revision/09_external")
META_SHA="1d73d4047c8691ea38aa1c7243d1a8e354ab79fb644950818957ae7cdb7f11c9"
PARENT_SHA="cfffbfd54716e3942d6851ff92b202e596e8ba1972c47e39d78b68376d1b3761"
PINS={
 "eligible_pairs.tsv":"70c4bce3ba8d37aab824d7a9503d7589a814c7779de74932e4b0add8cfd4f4b9",
 "TCGA_download_files.tsv":"6d3f9cc03694219c419e4e78cfa071b74d2345216ebcb8afd997edc7ce252fdd",
 "frozen_gene_universe.tsv":"9bb665998d75097a87a5cf3e38a43c9011b5cfba648507c02b4c15fe6ec5f9ff",
 "GPL4133_probe_gene_audit.tsv":"77ec53afc9984b972fbd208fd2be8b33ce206bf7da76813fe8e05e67495a8ff3",
 "GPL4133_probe_gene_map.tsv":"68199025882a75f3b774ec0c8faf3688193768a5e6e173423ecffb69787cb121",
 "GPL13607_probe_gene_audit.tsv":"42876cb2ef74223fdef5b5890780700fd872494bf12a0a633952b4576be0b422",
 "GPL13607_probe_gene_map.tsv":"639e9356588201eba183192cd41005c3b80276ba1f630ffa8d9cd471d19fbc5b",
}
GEO={"GSE70905":("GPL4133",137,45015,47),
     "GSE70947":("GPL13607",296,62976,147)}
GDC="https://api.gdc.cancer.gov/data/"
MISSING={"","na","nan","null","n/a","--","#n/a"}
SPECIAL={"N_unmapped","N_multimapping","N_noFeature","N_ambiguous"}
MAX_GEO_BYTES=512*1024*1024
BLOCK=1024*1024

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def digests(path):
    hs=hashlib.sha256();hm=hashlib.md5()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(BLOCK),b""):hs.update(b);hm.update(b)
    return hs.hexdigest(),hm.hexdigest()

def sha(path):return digests(path)[0]

def read(path):return pd.read_csv(path,sep="\t",dtype=str,keep_default_na=False)

def write_json(obj,path):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)

def write_tsv(rows,path):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(path,sep="\t",index=False,lineterminator="\n")

def save_npz(path,**arrays):
    require(all(np.asarray(x).dtype.kind!="O" for x in arrays.values()),"Object array prohibited")
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)

def load_manifest(elig,meta):
    r=json.loads((elig/"run_info.json").read_text(encoding="utf-8"))
    require(r["status"]=="METADATA_ELIGIBILITY_READY_FOR_REVIEW" and not r["errors"] and r["parent_run_info_sha256"]==PARENT_SHA,
            "Step 09b final receipt not found or incomplete")
    for name,h in r["output_sha256"].items():
        require(sha(elig/name)==h,f"09b output hash mismatch: {name}")
    for name,h in PINS.items():
        require(sha(elig/name)==h,f"Frozen 09b input mismatch: {name}")
    require(sha(meta/"run_info.json")==META_SHA,"09a metadata receipt changed")
    mr=json.loads((meta/"run_info.json").read_text(encoding="utf-8"))
    for name,h in mr["output_sha256"].items():require(sha(meta/name)==h,f"09a input mismatch: {name}")
    pairs=read(elig/"eligible_pairs.tsv")
    require(pairs.groupby("cohort").size().to_dict()=={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109}
            and pairs.status.eq("eligible_metadata").all() and pairs.patient_id.is_unique,"External pair count/identity mismatch")
    require(len(set(pairs.tumor_sample)|set(pairs.normal_sample))==606,"Repeated or overlapping sample IDs")
    files=read(elig/"TCGA_download_files.tsv")
    require(len(files)==218 and files.id.is_unique and files["sample"].is_unique,"TCGA file manifest invalid")
    t=pairs[pairs.cohort=="TCGA-BRCA"]
    expected={(x.patient_id,role,getattr(x,role+"_file_id"),getattr(x,role+"_sample"))
              for x in t.itertuples() for role in ("tumor","normal")}
    require(expected==set(files[["patient_id","role","id","sample"]].itertuples(index=False,name=None)),"TCGA pair/file manifest mismatch")
    require(files.id.str.fullmatch(r"[0-9a-f-]{36}").all() and files.md5.str.fullmatch(r"[0-9a-f]{32}").all()
            and files.filename.str.fullmatch(r"[0-9a-f-]{36}\.rna_seq\.augmented_star_gene_counts\.tsv").all()
            and files["size"].str.fullmatch(r"[0-9]+").all() and files["size"].astype(int).between(1,20*1024*1024).all(),
            "Unexpected TCGA file name, size, UUID or MD5")
    require(files["size"].astype(int).sum()==925329020,"Frozen TCGA bytes mismatch")
    g=read(elig/"frozen_gene_universe.tsv")
    require(g.gene.is_unique and all(set(g[c])<={"True","False"} for c in ("original_gene","lincs_gene","ppi_lcc_gene")),"Frozen gene universe invalid")
    original=set(g.loc[g.original_gene=="True","gene"]);land=set(g.loc[g.lincs_gene=="True","gene"]);lcc=set(g.loc[g.ppi_lcc_gene=="True","gene"])
    require(len(original)==13098 and len(land)==977 and len(original&land)==957 and len(original&lcc)==7447 and len(lcc)==9823,"Frozen gene counts mismatch")
    return pairs,files,(original,land,lcc),mr

def download(url,dest,expected_size=None,expected_md5=None,limit=MAX_GEO_BYTES,validator=None):
    """Restart only failed files. Never replace a valid cached file."""
    dest.parent.mkdir(parents=True,exist_ok=True)
    side=dest.with_suffix(dest.suffix+".receipt.json")
    def verify(p):
        n=p.stat().st_size
        require(n>0 and n<=limit,"Invalid download byte count")
        if expected_size is not None: require(n==expected_size,"GDC manifest size mismatch")
        hh,mm=digests(p)
        if expected_md5 is not None:require(mm==expected_md5,"GDC manifest MD5 mismatch")
        if validator:validator(p)
        return {"path":str(dest),"url":url,"bytes":n,"sha256":hh,"md5":mm}
    if dest.exists():
        # A cached file with changed bytes is an audit failure, not silently replaced.
        info=verify(dest)
        if side.exists():
            prior=json.loads(side.read_text(encoding="utf-8"))
            require(all(prior[k]==info[k] for k in ("url","bytes","sha256","md5")),"Cached file receipt mismatch")
        else:
            write_json(info,side)
        return dict(info,reused=True)
    for attempt in range(1,4):
        temp=dest.with_suffix(dest.suffix+".part")
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"external-breast-expression-audit/1.0","Accept-Encoding":"identity"})
            with urllib.request.urlopen(req,timeout=90) as resp,temp.open("wb") as f:
                n=0
                for b in iter(lambda:resp.read(BLOCK),b""):
                    n+=len(b);require(n<=limit and (expected_size is None or n<=expected_size),"Download exceeded size guard")
                    f.write(b)
            info=verify(temp)
            temp.replace(dest);write_json(info,side)
            return dict(info,reused=False)
        except Exception as e:
            temp.unlink(missing_ok=True)
            if attempt==3:raise RuntimeError(f"Download failed for {url}: {e}") from e
            time.sleep(2**attempt)
    raise AssertionError("unreachable")

def geo_header(f):
    lines=[];n=0
    for line in f:
        n+=len(line);require(n<8*1024*1024,"GEO metadata header safety guard")
        lines.append(line)
        if line.strip()=="!series_matrix_table_begin":break
    require(lines and lines[-1].strip()=="!series_matrix_table_begin","GEO table start not found")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()

def validate_geo_header(path,expected_sha):
    with gzip.open(path,"rt",encoding="utf-8-sig",newline=None) as f:
        require(geo_header(f)==expected_sha,"GEO header differs from 09a snapshot")

def parse_geo(path,header_sha,all_samples,selected,nrows):
    x=np.empty((nrows,len(selected)),dtype=np.float64)
    row_ids=[];missing_tokens={}
    with gzip.open(path,"rt",encoding="utf-8-sig",newline=None) as f:
        require(geo_header(f)==header_sha,"GEO header differs from 09a snapshot")
        reader=csv.reader(f,delimiter="\t",quotechar='"')
        head=next(reader)
        require(head[0]=="ID_REF" and len(head[1:])==len(all_samples)
                and len(set(head[1:]))==len(all_samples) and set(head[1:])==set(all_samples),
                "GEO matrix sample IDs differ from audited metadata")
        lookup={v:i for i,v in enumerate(head)}
        idx=[lookup[v] for v in selected]
        finished=False
        for r in reader:
            if len(r)==1 and r[0].strip()=="!series_matrix_table_end":
                finished=True;break
            if not r or r==[""]:continue
            i=len(row_ids)
            require(i<nrows and len(r)==len(head),f"Unexpected GEO row shape at {i+1}")
            probe=r[0].strip()
            require(re.fullmatch(r"\d+",probe) is not None,"Non-numeric feature ID")
            row_ids.append(probe)
            vals=[]
            for j in idx:
                s=r[j].strip()
                if s.lower() in MISSING:
                    missing_tokens[s]=missing_tokens.get(s,0)+1
                    vals.append(np.nan)
                else:
                    try:v=float(s)
                    except ValueError as e:raise RuntimeError(f"Unrecognized GEO value {s!r} at feature {probe}, sample {head[j]}") from e
                    require(np.isfinite(v),f"Unexpected infinite/nonfinite GEO value at {probe}, {head[j]}")
                    vals.append(v)
            x[i]=vals
        require(finished and len(row_ids)==nrows and len(set(row_ids))==nrows,"GEO row count, ID uniqueness or table end mismatch")
        # Consume the gzip remainder to verify its CRC and detect truncation.
        for line in f:require(not line.strip(),"Unexpected content after GEO expression table")
    return np.asarray(row_ids,dtype=str),x,missing_tokens

def value_stats(v):
    f=v[np.isfinite(v)];n=len(f)
    if not n:return {"n_rows":len(v),"n_finite":0,"n_missing":len(v),"fraction_missing":1.0,"min":None,"p01":None,"median":None,"p99":None,"max":None,"fraction_negative":None,"fraction_zero":None,"qc_flag":"all_missing"}
    q=np.quantile(f,[.01,.5,.99])
    return {"n_rows":len(v),"n_finite":n,"n_missing":len(v)-n,"fraction_missing":float(1-n/len(v)),
            "min":float(f.min()),"p01":float(q[0]),"median":float(q[1]),"p99":float(q[2]),"max":float(f.max()),
            "fraction_negative":float(np.mean(f<0)),"fraction_zero":float(np.mean(f==0)),
            "qc_flag":"constant_profile" if f.min()==f.max() else ""}

def pair_measured(genes,both,original,land,lcc):
    g=set(genes[both])-{""}
    return dict(n_measured_genes=len(g),n_original_genes=len(g&original),
                n_original_lincs_landmarks=len(g&original&land),n_original_ppi_lcc_genes=len(g&original&lcc),
                n_paired_finite_rows=int(both.sum()))

def geo_qc(cohort,pairs,elig,meta,mr,refs,raw,matdir,qdir,downloads):
    platform,ns,nrows,npairs=GEO[cohort]
    p=pairs[pairs.cohort==cohort].sort_values("patient_id")
    require(len(p)==npairs and set(p.platform)=={platform},"Wrong GEO eligible pairs")
    selected=[s for row in p.itertuples() for s in (row.tumor_sample,row.normal_sample)]
    md=read(meta/f"{cohort}_samples.tsv")
    require(len(md)==ns and md.sample_id.is_unique,"GEO metadata count mismatch")
    h=mr["sources"][cohort]["header_sha256"];url=mr["sources"][cohort]["source_url"]
    path=raw/"geo"/f"{cohort}_series_matrix.txt.gz"
    print(f"{cohort}: downloading/reusing provider processed matrix",flush=True)
    receipt=download(url,path,validator=lambda p:validate_geo_header(p,h));downloads.append(dict(cohort=cohort,**receipt))
    ids,x,missing=parse_geo(path,h,md.sample_id.tolist(),selected,nrows)
    audit=read(elig/f"{platform}_probe_gene_audit.tsv");mapping=read(elig/f"{platform}_probe_gene_map.tsv")
    require(audit.probe_id.is_unique and mapping.probe_id.is_unique and set(mapping.probe_id)<=set(audit.probe_id),"Platform mapping malformed")
    known=set(audit.probe_id);unknown=set(ids)-known;absent=known-set(ids)
    ignore=set(audit.loc[audit.control_type.str.lower()=="ignore","probe_id"])
    # Exact observed ID join; no assumption that the 205-row difference equals ignored IDs.
    require(not unknown,f"{cohort}: {len(unknown)} matrix IDs not in audited platform")
    genes=np.asarray(mapping.set_index("probe_id").gene.reindex(ids).fillna("").tolist(),dtype=str)
    write_tsv(pd.DataFrame({"probe_id":sorted(absent),"marked_ignore":[x in ignore for x in sorted(absent)]}),qdir/f"{cohort}_platform_rows_absent.tsv")
    info={"cohort":cohort,"platform":platform,"n_provider_samples":ns,"n_selected_samples":len(selected),
          "n_matrix_rows":len(ids),"n_platform_rows":len(audit),"n_absent_platform_ids":len(absent),
          "n_unknown_matrix_ids":len(unknown),"n_ignore_ids":len(ignore),"absent_ids_exactly_ignore":absent==ignore,
          "n_matrix_rows_with_mapping":int((genes!="").sum()),"n_mapped_rows_missing_from_matrix":len(set(mapping.probe_id)-set(ids)),
          "source_header_sha256":h,"missing_tokens":missing,
          "measurement_scale":"provider processed; not assigned as log or linear in 09c"}
    write_json(info,qdir/f"{cohort}_matrix_id_audit.json")
    save_npz(matdir/f"{cohort}_provider_probe_values.npz",row_ids=ids,sample_ids=np.asarray(selected,dtype=str),values=x,
             measurement=np.asarray("provider_processed_scale_not_yet_adjudicated"))
    sample_q=[];pair_q=[]
    for i,row in enumerate(p.itertuples()):
        t=x[:,2*i];n=x[:,2*i+1]
        for role,s,v in (("tumor",row.tumor_sample,t),("normal",row.normal_sample,n)):
            sample_q.append(dict(cohort=cohort,patient_id=row.patient_id,sample_id=s,role=role,measurement="provider_processed",**value_stats(v)))
        both=np.isfinite(t)&np.isfinite(n)
        counts=pair_measured(genes,both,*refs)
        flag=[]
        if counts["n_original_lincs_landmarks"]==0:flag.append("no_paired_landmarks")
        if counts["n_original_ppi_lcc_genes"]==0:flag.append("no_paired_network_genes")
        if both.any() and np.array_equal(t[both],n[both]):flag.append("identical_on_observed_rows")
        pair_q.append(dict(cohort=cohort,patient_id=row.patient_id,tumor_sample=row.tumor_sample,normal_sample=row.normal_sample,
                           **counts,metadata_flags=row.flags,qc_flag=";".join(flag)))
    print(f"{cohort}: {len(p)} pairs, {len(ids)} probes, {min(z['n_original_lincs_landmarks'] for z in pair_q)}–{max(z['n_original_lincs_landmarks'] for z in pair_q)} paired landmarks",flush=True)
    return sample_q,pair_q,info

def star_file(path):
    # Only provider-specified unstranded counts and TPM. Special summary rows are not genes.
    with path.open("r",encoding="utf-8-sig") as f:
        comments=[]
        for line in f:
            if line.startswith("#"):comments.append(line.rstrip("\r\n"))
            else:break
        else:raise RuntimeError("Missing GDC TSV header")
        require(line.split("\t")[0]=="gene_id","Unexpected GDC TSV header")
    d=pd.read_csv(path,sep="\t",comment="#",dtype=str,keep_default_na=False,
                  usecols=["gene_id","gene_name","gene_type","unstranded","tpm_unstranded"])
    require(d.gene_id.is_unique and d.gene_id.ne("").all(),"Duplicate/empty GDC gene IDs")
    special=d[d.gene_id.isin(SPECIAL)]
    require(set(special.gene_id)==SPECIAL,"Missing STAR count summary rows")
    genes=d[~d.gene_id.isin(SPECIAL)].copy().reset_index(drop=True)
    require(genes.gene_id.str.fullmatch(r"ENSG\d+(?:\.\d+)?(?:_PAR_Y)?").all(),"Unexpected non-Ensembl gene ID in STAR data")
    require(len(genes)>0,"Empty STAR gene axis")
    counts=pd.to_numeric(genes.unstranded,errors="raise").to_numpy(dtype=np.float64)
    tpm=pd.to_numeric(genes.tpm_unstranded,errors="raise").to_numpy(dtype=np.float64)
    require(np.isfinite(counts).all() and np.isfinite(tpm).all() and (counts>=0).all() and (tpm>=0).all() and np.equal(counts,np.floor(counts)).all() and counts.max()<2**53,"Invalid STAR counts or TPM")
    special_counts={row.gene_id:int(row.unstranded) for row in special.itertuples()}
    require(all(v>=0 for v in special_counts.values()),"Negative STAR summary counts")
    return genes[["gene_id","gene_name","gene_type"]],counts,tpm,comments,special_counts

def star_map(axis,refs):
    original,land,lcc=refs;known=original|land|lcc
    # Keep symbols only when there is exactly one Ensembl gene row in the file.
    # No forced mapping of duplicated symbols or removal of version suffixes.
    name=axis.gene_name
    duplicate=name.duplicated(keep=False)
    exact=name.isin(known)&name.ne("")
    chosen=~duplicate&exact
    m=axis.copy()
    m["status"]=np.where(name.eq(""),"missing_gene_name",np.where(duplicate,"ambiguous_duplicate_gene_name",np.where(exact,"mapped_exact_frozen","outside_frozen_universe")))
    m["original_gene"]=chosen&name.isin(original)
    m["lincs_gene"]=chosen&name.isin(land)
    m["ppi_lcc_gene"]=chosen&name.isin(lcc)
    return m,chosen.to_numpy()

def tcga_qc(pairs,files,refs,raw,matdir,qdir,downloads,workers):
    p=pairs.sort_values("patient_id")
    fm=files.set_index("id").to_dict("index")
    ordered=[]
    for row in p.itertuples():
        for role in ("tumor","normal"):
            fid=getattr(row,role+"_file_id")
            x=fm[fid];ordered.append(dict(id=fid,**x))
    def task(r):
        dest=raw/"tcga"/r["id"]/r["filename"]
        q=download(GDC+r["id"],dest,expected_size=int(r["size"]),expected_md5=r["md5"],limit=20*1024*1024)
        return dict(cohort="TCGA-BRCA",patient_id=r["patient_id"],role=r["role"],sample_id=r["sample"],file_id=r["id"],**q)
    receipts={}
    print(f"TCGA-BRCA: acquiring {len(ordered)} STAR files; verified files are reused",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future={pool.submit(task,r):r for r in ordered}
        for i,f in enumerate(as_completed(future),1):
            r=future[f]
            try:
                result=f.result()
                receipts[r["id"]]=result;downloads.append(result)
            except Exception as e:
                downloads.append({"cohort":"TCGA-BRCA","patient_id":r["patient_id"],"file_id":r["id"],"role":r["role"],"sample_id":r["sample"],"error":str(e)})
            if i%10==0 or i==len(ordered):print(f"TCGA downloads checked: {i}/{len(ordered)}",flush=True)
    require(len(receipts)==len(ordered),f"{len(ordered)-len(receipts)} TCGA files failed; rerun after inspecting downloaded-file inventory")
    axis0=None;comments0=None;mask=None;tpm_columns=[];count_columns=[];sample_q=[];pair_q=[]
    for i,r in enumerate(ordered,1):
        axis,counts,tpm,comments,special=star_file(Path(receipts[r["id"]]["path"]))
        if axis0 is None:
            require(len(axis)>50000,"Unexpectedly short STAR gene axis")
            axis0=axis;comments0=comments
            mapping,mask=star_map(axis,refs)
            write_tsv(mapping,qdir/"TCGA_BRCA_gene_map_audit.tsv")
            genes=axis.loc[mask,"gene_name"].to_numpy(dtype=str)
            rowids=axis.loc[mask,"gene_id"].to_numpy(dtype=str)
            require(len(genes)==len(set(genes)) and len(set(genes)&refs[0]&refs[1])>0,"No uniquely mapped TCGA landmarks")
        else:
            require(axis.equals(axis0) and comments==comments0,f"STAR gene annotation/model differs across files: {r['id']}")
        tpm_columns.append(tpm[mask]);count_columns.append(counts[mask].astype(np.int64))
        row=dict(cohort="TCGA-BRCA",patient_id=r["patient_id"],sample_id=r["sample"],role=r["role"],measurement="TPM_unstranded",**value_stats(tpm))
        row.update(content_gene_rows=len(axis),mapped_expression_rows=int(mask.sum()),TPM_sum_all_genes=float(tpm.sum()),
                   unstranded_count_sum_all_genes=int(counts.sum()),**special)
        if tpm.sum()==0 or counts.sum()==0:row["qc_flag"]="zero_library_or_tpm"
        # A grossly unexpected TPM total merits review, not an outcome-based exclusion.
        elif not np.isclose(tpm.sum(),1e6,rtol=.01):row["qc_flag"]=(row["qc_flag"]+";unexpected_TPM_sum").strip(";")
        sample_q.append(row)
        if i%25==0 or i==len(ordered):print(f"TCGA STAR parsed: {i}/{len(ordered)}",flush=True)
    X=np.column_stack(tpm_columns);C=np.column_stack(count_columns)
    sample_ids=np.asarray([r["sample"] for r in ordered],dtype=str)
    save_npz(matdir/"TCGA_BRCA_provider_TPM_counts.npz",gene_ids=rowids,gene_symbols=genes,sample_ids=sample_ids,
             tpm_unstranded=X,unstranded_counts=C,measurement=np.asarray("GDC_STAR_unstranded_TPM_and_raw_counts"))
    landmark_mask=np.isin(genes,list(refs[0]&refs[1]))
    for i,row in enumerate(p.itertuples()):
        t=X[:,2*i];n=X[:,2*i+1];both=np.isfinite(t)&np.isfinite(n)
        counts=pair_measured(genes,both,*refs)
        flag=[]
        if counts["n_original_lincs_landmarks"]==0:flag.append("no_paired_landmarks")
        if counts["n_original_ppi_lcc_genes"]==0:flag.append("no_paired_network_genes")
        if np.array_equal(t,n):flag.append("identical_on_observed_rows")
        pair_q.append(dict(cohort="TCGA-BRCA",patient_id=row.patient_id,tumor_sample=row.tumor_sample,normal_sample=row.normal_sample,
                           **counts,n_original_lincs_nonzero_in_either=int((landmark_mask&((t>0)|(n>0))).sum()),
                           metadata_flags=row.flags,qc_flag=";".join(flag)))
    info=dict(cohort="TCGA-BRCA",n_selected_pairs=len(p),n_files=len(ordered),gene_model_comments=comments0,
              n_star_gene_rows=len(axis0),n_missing_gene_name_rows=int(axis0.gene_name.eq("").sum()),n_duplicate_gene_name_rows=int(axis0.gene_name.duplicated(keep=False).sum()),
              n_exact_unique_frozen_genes=len(genes),n_original_genes=len(set(genes)&refs[0]),
              n_original_lincs_landmarks=len(set(genes)&refs[0]&refs[1]),
              n_original_ppi_lcc_genes=len(set(genes)&refs[0]&refs[2]),axis_identical_all_files=True,
              measurement_scale="provider unstranded TPM and raw counts; no log or other conversion")
    write_json(info,qdir/"TCGA_BRCA_matrix_id_audit.json")
    print(f"TCGA-BRCA: {len(p)} pairs, {info['n_original_lincs_landmarks']} exact unique original LINCS genes",flush=True)
    return sample_q,pair_q,info

def self_test():
    with tempfile.TemporaryDirectory() as dd:
        d=Path(dd);g=d/"toy.gz"
        hdr='!Series_geo_accession\t"GSETEST"\n!series_matrix_table_begin\n'
        with gzip.open(g,"wt",encoding="utf-8",newline="\n") as f:
            f.write(hdr+'"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\n"1"\t2.0\tNA\t1\n"2"\t3.0\t4\t5\n!series_matrix_table_end\n')
        ids,x,missing=parse_geo(g,hashlib.sha256(hdr.encode()).hexdigest(),["GSM1","GSM2","GSM3"],["GSM2","GSM1"],2)
        require(np.isnan(x[0,0]) and x[1,0]==4 and x[0,1]==2 and missing=={"NA":1},"GEO test failed")
        q=d/"toy.tsv"
        q.write_text("# gene-model: synthetic\n"+"gene_id\tgene_name\tgene_type\tunstranded\ttpm_unstranded\n"+
          "".join(f"{s}\t\t\t0\t\n" for s in sorted(SPECIAL))+
          "ENSG000001.1\tTP53\tprotein_coding\t10\t200.5\nENSG000002.2\tDUP\tprotein_coding\t20\t300\nENSG000003.1\tDUP\tprotein_coding\t10\t499.5\n",encoding="utf-8")
        axis,counts,tpm,comments,special=star_file(q)
        m,k=star_map(axis,({"TP53","DUP"},{"TP53"},{"TP53"}))
        require(k.tolist()==[True,False,False] and counts[0]==10 and tpm[0]==200.5,"STAR test failed")
        save_npz(d/"toy.npz",row_ids=ids,values=x)
        with np.load(d/"toy.npz",allow_pickle=False) as z:require(np.array_equal(z["row_ids"],ids) and np.allclose(z["values"],x,equal_nan=True),"NPZ test failed")
    print("SELF-TEST PASS — GEO sample reordering, missing values, STAR special rows/duplicate symbols, safe NPZ",flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eligibility",type=Path,default=ROOT/"02_eligibility_final")
    ap.add_argument("--metadata",type=Path,default=ROOT/"01_metadata")
    ap.add_argument("--raw",type=Path,default=ROOT/"03_expression_raw")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--manifest-only",action="store_true",help="Verify inputs without downloading")
    a=ap.parse_args();self_test()
    if a.self_test:return 0
    require(1<=a.workers<=8,"Use one to eight download workers")
    pairs,files,refs,mr=load_manifest(a.eligibility,a.metadata)
    if a.manifest_only:
        print("MANIFEST PASS — 303 external pairs and 218 TCGA files, verified frozen inputs.");return 0
    out=a.out or ROOT/("03_expression_qc_pilot" if a.pilot else "03_expression_qc")
    qdir=out/"qc";matdir=out/"matrices"
    require(not (qdir/"run_info.json").exists(),"Output receipt exists; choose a fresh --out to rerun. Raw cache is reusable.")
    qdir.mkdir(parents=True,exist_ok=True);matdir.mkdir(exist_ok=True);a.raw.mkdir(parents=True,exist_ok=True)
    require(not list(matdir.iterdir()) and not list(qdir.iterdir()),"Existing partial output; use a fresh --out. Raw cache is reusable.")
    tcga=pairs[pairs.cohort=="TCGA-BRCA"].sort_values("patient_id")
    if a.pilot:tcga=tcga.head(3)
    files=files[files.patient_id.isin(tcga.patient_id)]
    remaining=sum(int(r["size"]) for r in files.to_dict("records") if not (a.raw/"tcga"/r["id"]/r["filename"]).exists())
    require(shutil.disk_usage(a.raw).free>=remaining+2*1024**3 and shutil.disk_usage(out).free>=1024**3,"Insufficient disk space for downloads and QC matrices")
    downloads=[];sample_q=[];pair_q=[];infos=[];errors={}
    for cohort in GEO:
        try:
            s,p,i=geo_qc(cohort,pairs,a.eligibility,a.metadata,mr,refs,a.raw,matdir,qdir,downloads)
            sample_q+=s;pair_q+=p;infos.append(i)
        except Exception as e:
            errors[cohort]=str(e);print(f"{cohort}: REVIEW REQUIRED — {e}",flush=True)
    try:
        s,p,i=tcga_qc(tcga,files,refs,a.raw,matdir,qdir,downloads,a.workers)
        sample_q+=s;pair_q+=p;infos.append(i)
    except Exception as e:
        errors["TCGA-BRCA"]=str(e);print(f"TCGA-BRCA: REVIEW REQUIRED — {e}",flush=True)
    write_tsv(pd.DataFrame(downloads),qdir/"download_inventory.tsv")
    write_tsv(pd.DataFrame(sample_q),qdir/"sample_qc.tsv")
    write_tsv(pd.DataFrame(pair_q),qdir/"pair_qc.tsv")
    counts={}
    for co in ["GSE70905","GSE70947","TCGA-BRCA"]:
        p=[x for x in pair_q if x["cohort"]==co]
        s=[x for x in sample_q if x["cohort"]==co]
        if p:
            counts[co]={"pairs":len(p),"samples":len(s),"flagged_samples":sum(bool(x["qc_flag"]) for x in s),
                        "flagged_pairs":sum(bool(x["qc_flag"]) for x in p),
                        **{k:{"min":min(x[k] for x in p),"median":float(np.median([x[k] for x in p])),"max":max(x[k] for x in p)}
                           for k in ("n_original_genes","n_original_lincs_landmarks","n_original_ppi_lcc_genes")}}
    expected=194+len(tcga)
    nflags=sum(bool(x["qc_flag"]) for x in sample_q+pair_q)
    # Non-identical GPL4133 absent/ignore axes must be investigated rather than assumed.
    id_review=[x["cohort"] for x in infos if x.get("cohort")=="GSE70905" and not x.get("absent_ids_exactly_ignore")]
    status=("PARTIAL_REVIEW_REQUIRED" if errors or len(pair_q)!=expected else
            "STRUCTURAL_QC_REVIEW_REQUIRED" if nflags or id_review else "PILOT_READY_FOR_REVIEW" if a.pilot else "STRUCTURAL_QC_READY_FOR_REVIEW")
    receipt={"status":status,"utc":dt.datetime.now(dt.timezone.utc).isoformat(),"scope":"acquisition and structural QC only, no rankings or expression transformation",
             "pilot":a.pilot,"expected_pairs":expected,"parsed_pairs":len(pair_q),"parsed_samples":len(sample_q),"errors":errors,
             "qc_flags_count":nflags,"matrix_id_review":id_review,"cohort_summary":counts,"matrix_audits":infos,
             "source_eligibility_receipt_sha256":sha(a.eligibility/"run_info.json"),"source_metadata_receipt_sha256":META_SHA,
             "script_sha256":sha(Path(__file__)),"command":sys.argv,"raw_cache":str(a.raw),
             "versions":{"python":sys.version.split()[0],"numpy":np.__version__,"pandas":pd.__version__},
             "output_sha256":{str(f.relative_to(out)).replace("\\","/"):sha(f) for f in sorted(out.rglob("*")) if f.is_file()},
             "limitations":["The GEO downloads are complete provider series matrices; excluded columns are never used in QC or selected matrices.",
                            "The GEO provider processed measurement scale remains to be adjudicated; no log conversion or extra normalization applied.",
                            "Annotation-level counts require finite values in both members of a pair for at least one same mapped probe; duplicates not yet collapsed.",
                            "TCGA gene-name duplicates are excluded from the mapped matrix; unstranded raw counts and TPM retained. Zero TPM is a measured value, not missing.",
                            "No automatic clinical or patient-quality exclusions based on ranking metrics. Review sample flags and coverage before locking harmonization.",
                            "No harmonized scores, drug outcomes, or model performance computed. Both GEO cohorts are from one parent study. Pilot TCGA pairs are the first three sorted IDs, not selected by outcome."]}
    write_json(receipt,qdir/"run_info.json")
    print(json.dumps({k:receipt[k] for k in ("status","expected_pairs","parsed_pairs","parsed_samples","qc_flags_count","matrix_id_review","cohort_summary","errors")},indent=2),flush=True)
    if status=="PARTIAL_REVIEW_REQUIRED":return 2
    print("QC FILES READY FOR REVIEW — "+("pilot only" if a.pilot else "full cohort")+"; no ranking results.",flush=True)
    return 0
if __name__=="__main__":sys.exit(main())
