#!/usr/bin/env python3
"""Complete 09b from the two already downloaded, SHA-verified platform records.

No network access, expression data, labels for tuning, or drug rankings.
Preserve verified 02_eligibility_v2 unchanged; write 02_eligibility_final.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import re
import shutil
import sys
from pathlib import Path
import pandas as pd

ROOT=Path("major_revision/09_external")
PARENT_SHA="cfffbfd54716e3942d6851ff92b202e596e8ba1972c47e39d78b68376d1b3761"
COUNTS={"GPL4133":(45220,45015),"GPL13607":(62976,62976)}
SCHEMA={"GPL4133":("GENE_SYMBOL","CONTROL_TYPE"),"GPL13607":("GeneName","ControlType")}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def read(p):
    return pd.read_csv(p,sep="\t",dtype=str,keep_default_na=False)

def write_json(d,p):
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def table(path,platform):
    text=path.read_text(encoding="utf-8-sig")
    require(text.splitlines()[0]==f"^PLATFORM = {platform}","Wrong platform identity")
    require(text.count("!platform_table_begin")==1 and text.count("!platform_table_end")==1,"Missing or repeated platform table")
    require(not any(x.startswith("^SAMPLE") for x in text.splitlines()),"Unexpected sample record")
    t=text.split("!platform_table_begin",1)[1].split("!platform_table_end",1)[0].strip("\r\n")
    d=pd.read_csv(io.StringIO(t),sep="\t",dtype=str,keep_default_na=False)
    require(d.ID.is_unique and (d.ID!="").all() and d.ID.str.fullmatch(r"\d+").all(),"Invalid feature IDs")
    require(len(d)==COUNTS[platform][0],f"Unexpected platform row count: {platform}")
    return d

def valid_label(g):
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*",g)) and g.lower() not in {"nan","na","null","none","n/a","unknown"}

def map_platform(d,platform,original,landmarks,lcc,out):
    sym,ctl=SCHEMA[platform]
    require({sym,ctl}.issubset(d.columns),f"Unexpected schema {platform}")
    genes=d[sym].str.strip()
    controls=d[ctl].str.strip()
    known=original|landmarks|lcc
    if platform=="GPL4133":
        biological=controls.str.lower().eq("false")
        ignored=controls.str.lower().eq("ignore")
        require(set(controls)=={"FALSE","pos","ignore","neg"} and ignored.sum()==205,"Unexpected GPL4133 control types")
        require(len(d)-ignored.sum()==COUNTS[platform][1],"Ignore row count does not account for platform/sample discrepancy")
        label_ok=genes.map(valid_label)
        mapped=biological&label_ok
        reasons=pd.Series("ambiguous_or_missing_symbol",index=d.index)
        reasons.loc[~biological]="control_or_unverified_control_type"
        reasons.loc[mapped]="mapped"
        note="Provider GENE_SYMBOL, exact case-sensitive symbols; extra 205 platform rows equal the number marked ignore. Actual matrix IDs must be reconciled in 09c."
    else:
        require(set(controls)=={"0","1","-1"},"Unexpected GPL13607 control values")
        biological=controls.eq("0")
        require(d.loc[biological].groupby("ProbeName").GeneName.nunique().max()==1,"Conflicting labels for the same probe name")
        # GeneName is heterogeneous: an apparent token may be an accession or a
        # non-symbol label. Accept exact frozen-universe matches only, never
        # free-text descriptions, accessions, aliases, or inferred symbols.
        identifier=genes.str.match(r"^(?:ENST\d|ENSG\d|ENSP\d|[NX][MRP]_\d|[A-Z]{1,2}\d{5,}(?:\.\d+)?$)")
        # Restrict accession-like strings only when not already a known original
        # or LINCS symbol. Network-only identifiers matching these patterns are
        # not evidence of an unambiguous gene-symbol mapping.
        label_ok=genes.map(valid_label)&(~identifier|genes.isin(original|landmarks))
        mapped=biological&label_ok&genes.isin(known)
        reasons=pd.Series("outside_frozen_universe_or_unverified_label",index=d.index)
        reasons.loc[~label_ok]="ambiguous_or_missing_symbol"
        reasons.loc[~biological]="control_or_unverified_control_type"
        reasons.loc[mapped]="mapped"
        note="Provider GeneName is heterogeneous: only exact case-sensitive frozen-universe matches are accepted. No aliases, transcript-to-gene inference or free-text extraction."
    a=pd.DataFrame({"platform":platform,"probe_id":d.ID,"raw_gene_symbol":d[sym],
                    "gene":genes.where(mapped,""),"control_type":controls,"status":reasons,
                    "original_gene":mapped&genes.isin(original),"lincs_gene":mapped&genes.isin(landmarks),
                    "ppi_lcc_gene":mapped&genes.isin(lcc)})
    a.to_csv(out/f"{platform}_probe_gene_audit.tsv",sep="\t",index=False,lineterminator="\n")
    m=a[mapped][["probe_id","gene","original_gene","lincs_gene","ppi_lcc_gene"]]
    m.to_csv(out/f"{platform}_probe_gene_map.tsv",sep="\t",index=False,lineterminator="\n")
    g=set(m.gene)
    require(len(g&original&landmarks)>0 and len(g&original&lcc)>0,"No development coverage")
    return dict(platform=platform,n_features=len(d),reported_matrix_feature_count=COUNTS[platform][1],
                n_platform_only_count_difference=len(d)-COUNTS[platform][1],
                n_mapped_probes=int(mapped.sum()),status_counts=a.status.value_counts().to_dict(),
                n_unambiguous_genes=len(g),n_frozen_gene_matches=len(g&known),
                n_original_genes=len(g&original),n_lincs_landmarks=len(g&landmarks),
                n_original_lincs_landmarks=len(g&original&landmarks),
                n_ppi_lcc_genes=len(g&lcc),n_original_ppi_lcc_genes=len(g&original&lcc),
                original_lincs_missing=sorted((original&landmarks)-g),columns=list(d.columns),
                control_type_counts=controls.value_counts().to_dict(),annotation_rule=note),g

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,default=ROOT/"02_eligibility_v2")
    p.add_argument("--out",type=Path,default=ROOT/"02_eligibility_final")
    a=p.parse_args(); old=a.previous;out=a.out
    require(not out.exists(),"Destination exists: choose fresh --out")
    require(sha(old/"run_info.json")==PARENT_SHA,"Wrong previous run receipt")
    r=json.loads((old/"run_info.json").read_text(encoding="utf-8"))
    require(r["status"]=="PARTIAL_REVIEW_REQUIRED" and set(r["errors"])==set(COUNTS),"Prior state mismatch")
    for n,h in r["output_sha256"].items():require(sha(old/n)==h,f"Changed parent output: {n}")
    for k in ("TCGA_clinical",*COUNTS):
        name=r["references"][k]["path"].replace("\\","/").split("/")[-1]
        require(sha(old/"raw_reference"/name)==r["references"][k]["sha256"],f"Changed source reference: {k}")
    g=read(old/"frozen_gene_universe.tsv")
    require(g.gene.is_unique and all(set(g[c])<={"True","False"} for c in ("original_gene","lincs_gene","ppi_lcc_gene")),"Frozen gene universe invalid")
    original=set(g.loc[g.original_gene=="True","gene"])
    landmarks=set(g.loc[g.lincs_gene=="True","gene"])
    lcc=set(g.loc[g.ppi_lcc_gene=="True","gene"])
    require(len(landmarks)==977 and len(original&landmarks)==957 and len(lcc)==9823,"Frozen reference counts differ")
    eligible=read(old/"eligible_pairs.tsv")
    require(eligible.groupby("cohort").size().to_dict()=={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109},"Cohort counts differ")
    out.mkdir(parents=True)
    shutil.copytree(old/"raw_reference",out/"raw_reference")
    skip={"platform_coverage.json","GPL4133_probe_gene_audit.tsv","GPL4133_probe_gene_map.tsv"}
    for n in r["output_sha256"]:
        if n not in skip:shutil.copy2(old/n,out/n)
    shutil.copy2(old/"run_info.json",out/"platform_download_run_info.json")
    coverage=[];gene_sets={}
    for platform in COUNTS:
        d=table(out/"raw_reference"/f"{platform}_platform.soft",platform)
        c,genes=map_platform(d,platform,original,landmarks,lcc,out)
        coverage.append(c);gene_sets[platform]=genes
        print(f"{platform}: {c['n_original_lincs_landmarks']}/957 potential original landmarks, {c['n_original_genes']} original genes, {c['n_original_ppi_lcc_genes']} original network genes",flush=True)
    # The already-successful GPL4133 mapping must not change at all semantically.
    for n in ("GPL4133_probe_gene_audit.tsv","GPL4133_probe_gene_map.tsv"):
        require(read(old/n).equals(read(out/n)),f"Unexpected GPL4133 mapping change: {n}")
    common=set.intersection(*gene_sets.values())
    matched=original&landmarks&common
    write_json(coverage,out/"platform_coverage.json")
    pd.DataFrame({"gene":sorted(matched)}).to_csv(out/"shared_potential_lincs_landmarks.tsv",sep="\t",index=False,lineterminator="\n")
    summary={"n_original_genes":len(original),"n_original_lincs_landmarks":len(original&landmarks),
             "n_original_ppi_lcc_genes":len(original&lcc),"n_common_original_genes":len(common&original),
             "n_common_original_lincs_landmarks":len(matched),"n_common_original_ppi_lcc_genes":len(common&original&lcc),
             "note":"Annotation potential only, actual measured coverage and expression scale must be assessed in 09c/09d. This file is not a finalized harmonized scoring axis."}
    write_json(summary,out/"platform_common_coverage.json")
    refs=dict(r["references"])
    for k in ("TCGA_clinical",*COUNTS):
        n=refs[k]["path"].replace("\\","/").split("/")[-1]
        refs[k]=dict(refs[k],path=str(out/"raw_reference"/n),reused_from_verified_run=True)
    r.update(status="METADATA_ELIGIBILITY_READY_FOR_REVIEW",utc=dt.datetime.now(dt.timezone.utc).isoformat(),
             references=refs,errors={},platform_common_coverage=summary,
             parent_run_info_sha256=PARENT_SHA,script_sha256=sha(Path(__file__)),command=sys.argv,
             repair_note="GPL4133 205-row discrepancy accounted for by ignore controls, pending actual matrix ID join. GPL13607 exact frozen-universe GeneName mapping only. No expression or drug rankings.",
             output_sha256={x.name:sha(x) for x in sorted(out.iterdir()) if x.is_file()})
    for n,h in json.loads((old/"run_info.json").read_text())["output_sha256"].items():
        if n not in skip:require(r["output_sha256"][n]==h,f"Preserved artifact changed: {n}")
    write_json(r,out/"run_info.json")
    print(json.dumps(summary,indent=2))
    print("CHECKS PASSED — 09b metadata complete; 303 provisional external pairs; expression QC pending.",flush=True)

if __name__=="__main__":main()
