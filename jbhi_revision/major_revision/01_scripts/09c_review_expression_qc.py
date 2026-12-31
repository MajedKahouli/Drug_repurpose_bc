#!/usr/bin/env python3
"""Document 09c structural QC and reconcile GPL4133 absent platform IDs.
Does not alter the downloaded data, 09c receipt, cohorts, or rankings.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path("major_revision/09_external")
MAP_SHA="77ec53afc9984b972fbd208fd2be8b33ce206bf7da76813fe8e05e67495a8ff3"
ELIG_SHA="70c4bce3ba8d37aab824d7a9503d7589a814c7779de74932e4b0add8cfd4f4b9"
FILES_SHA="6d3f9cc03694219c419e4e78cfa071b74d2345216ebcb8afd997edc7ce252fdd"
GEO_RAW={"GSE70905":"527725ba284a41b95b8e7b044bd069a018f261a7a98c5e2d73a004521d54223b",
         "GSE70947":"6994afbefab0c15fe7a526f99f724d4264dbd43a903acb66a2323705ec7b5a6f"}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def require(ok,message):
    if not ok:raise RuntimeError(message)

def read(p):return pd.read_csv(p,sep="\t",dtype=str,keep_default_na=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=ROOT/"03_expression_qc")
    p.add_argument("--eligibility",type=Path,default=ROOT/"02_eligibility_final")
    p.add_argument("--qc-only",action="store_true",help="Review a report-only ZIP; no matrix-byte verification")
    a=p.parse_args();q=a.run/"qc";e=a.eligibility
    receipt=q/"run_info.json";r=json.loads(receipt.read_text(encoding="utf-8"))
    require(r["status"] in {"STRUCTURAL_QC_REVIEW_REQUIRED","STRUCTURAL_QC_READY_FOR_REVIEW","PILOT_READY_FOR_REVIEW"} and not r["errors"],"Incomplete acquisition")
    for name,h in r["output_sha256"].items():
        if not a.qc_only or name.startswith("qc/"):
            require(sha(a.run/name)==h,f"Output changed: {name}")
    for name,h in [("GPL4133_probe_gene_audit.tsv",MAP_SHA),("eligible_pairs.tsv",ELIG_SHA),("TCGA_download_files.tsv",FILES_SHA)]:
        require(sha(e/name)==h,f"Frozen input changed: {name}")
    patients=read(e/"eligible_pairs.tsv")
    expected=patients if not r["pilot"] else pd.concat([patients[patients.cohort!="TCGA-BRCA"],patients[patients.cohort=="TCGA-BRCA"].sort_values("patient_id").head(3)])
    pair=read(q/"pair_qc.tsv");sample=read(q/"sample_qc.tsv")
    cols=["cohort","patient_id","tumor_sample","normal_sample"]
    require(set(pair[cols].itertuples(index=False,name=None))==set(expected[cols].itertuples(index=False,name=None)) and len(pair)==len(expected),"QC pair identity mismatch")
    expect_s={(x.cohort,x.patient_id,role,getattr(x,role+"_sample")) for x in expected.itertuples() for role in ("tumor","normal")}
    require(set(sample[["cohort","patient_id","role","sample_id"]].itertuples(index=False,name=None))==expect_s and len(sample)==2*len(expected),"QC sample identity mismatch")
    inv=read(q/"download_inventory.tsv")
    require(len(inv)==2+2*(3 if r["pilot"] else 109),"Download inventory count mismatch")
    for k,v in GEO_RAW.items():require(inv.loc[inv.cohort==k,"sha256"].tolist()==[v],f"Different GEO source: {k}")
    d=read(e/"TCGA_download_files.tsv");t=inv[inv.cohort=="TCGA-BRCA"]
    f=d[d.patient_id.isin(expected.loc[expected.cohort=="TCGA-BRCA","patient_id"])]
    require(t.file_id.is_unique and set(t.file_id)==set(f.id),"TCGA file set mismatch")
    joined=t.merge(f,left_on="file_id",right_on="id",validate="one_to_one")
    require(joined.md5_x.eq(joined.md5_y).all() and joined.bytes.eq(joined["size"]).all() and joined.sample_id.eq(joined["sample"]).all(),"TCGA manifest mismatch")
    missing=read(q/"GSE70905_platform_rows_absent.tsv");m=read(e/"GPL4133_probe_gene_audit.tsv")
    require(m.probe_id.is_unique and missing.probe_id.is_unique and set(missing.probe_id)=={str(i) for i in range(45016,45221)},"GPL4133 missing feature ID set changed")
    absent=m[m.probe_id.isin(missing.probe_id)];present=m[~m.probe_id.isin(missing.probe_id)]
    require(len(m)==45220 and len(present)==45015,"Platform counts changed")
    require(set(present.probe_id)=={str(i) for i in range(1,45016)},"Feature ID complement mismatch")
    audit=json.loads((q/"GSE70905_matrix_id_audit.json").read_text(encoding="utf-8"))
    require(audit["n_unknown_matrix_ids"]==0 and audit["n_absent_platform_ids"]==205 and audit["n_mapped_rows_missing_from_matrix"]==120,"Matrix reconciliation report changed")
    require(set(absent.loc[absent.control_type=="ignore","probe_id"])==set(missing.loc[missing.marked_ignore=="True","probe_id"]),"Ignore classification mismatch")
    if not a.qc_only:
        with np.load(a.run/"matrices/GSE70905_provider_probe_values.npz",allow_pickle=False) as z:
            require(len(z["row_ids"])==45015 and set(z["row_ids"].astype(str))==set(present.probe_id),"Matrix row IDs differ from reconciled complement")
    def genes(x,land=False):
        mask=x.original_gene=="True"
        if land:mask&=x.lincs_gene=="True"
        return set(x.loc[mask,"gene"])-{""}
    lost=genes(absent)-genes(present)
    lost_lm=genes(absent,True)-genes(present,True)
    nflags=int(pair.qc_flag.ne("").sum()+sample.qc_flag.ne("").sum())
    other_review=[x for x in r.get("matrix_id_review",[]) if x!="GSE70905"]
    status=("REVIEW_REQUIRED_OTHER_QC" if nflags or other_review else
            "QC_REPORT_RECONCILED_MATRICES_NOT_VERIFIED" if a.qc_only else
            "PILOT_QC_REVIEWED" if r["pilot"] else "FULL_STRUCTURAL_QC_REVIEWED")
    result={
        "status":status,"utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_run_info_sha256":sha(receipt),"review_script_sha256":sha(Path(__file__)),
        "pilot":r["pilot"],"n_pairs":len(pair),"n_samples":len(sample),
        "matrix_bytes_verified":not a.qc_only,"automated_qc_flags":nflags,"other_matrix_review":other_review,
        "GPL4133":{"platform_rows":len(m),"actual_matrix_rows":len(present),"absent_ids_start":45016,"absent_ids_end":45220,
                   "n_absent":len(absent),"n_absent_ignore":int(absent.control_type.eq("ignore").sum()),
                   "absent_rows_by_control_and_mapping":{f"{x[0]}:{x[1]}":int(v) for x,v in absent.groupby(["control_type","status"]).size().items()},
                   "n_absent_mapped_probes":int(absent.status.eq("mapped").sum()),
                   "n_original_genes_lost_from_annotation":len(lost),"lost_original_genes":sorted(lost),
                   "n_original_lincs_genes_lost_from_annotation":len(lost_lm),"lost_original_lincs_genes":sorted(lost_lm),
                   "decision":"Use exact observed feature-ID join; absent features are unavailable, not zero or imputed. Provider reason for truncation unknown. No patient excluded by this reconciliation."},
        "cohort_summary":r["cohort_summary"],
        "note":"Structural QC only. No clinical sensitivity claim, no scale assignment, no harmonization or rankings. GEO coverage is pair-specific; no outcome-dependent filtering."
    }
    out=q/"structural_qc_review.json"
    require(not out.exists(),"Review already exists; preserve it")
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","n_pairs","n_samples","automated_qc_flags","GPL4133")},indent=2))
    return 2 if status=="REVIEW_REQUIRED_OTHER_QC" else 0

if __name__=="__main__":raise SystemExit(main())
