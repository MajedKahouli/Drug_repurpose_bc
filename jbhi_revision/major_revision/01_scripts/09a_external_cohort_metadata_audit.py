"""JBHI-03838-2026 — 09a: independent-cohort discovery, metadata audit and
development provenance freeze. Run from project root. Python standard library.

Downloads GEO Series Matrix headers ONLY (not expression rows), and open GDC
file metadata ONLY (not RNA-seq files). GEO pair IDs must be reviewed from
actual metadata before any sample is included. TCGA pairing candidates are
based on sample barcodes and independently corroborated sample type fields.
No clinical outcomes, expression preprocessing, fitting or ranking in 09a.

With --self-test, no files or network access. On partial acquisition failure
the directory remains an explicitly incomplete audit. Use --out for a new run.
"""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import platform
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode

ROOT = Path("major_revision")
GEO = {
    "GSE70947": {"platform": "GPL13607", "reported_samples": 296, "reported_pairs": 148},
    "GSE70905": {"platform": "GPL4133", "reported_samples": 137, "reported_pairs": 47},
}
PIN = {
    "03_results/pooled_ranking_evaluation/run_info.json": "a0e3debaf001d22aa969eeddee3c2587d4792299985b73e17b95e142a2e8d3bf",
    "03_results/network_benchmark/run_info.json": "de28a16d33b95761af19e707355589c6569314837f01625da95b41ccd9248d74",
    "03_results/transcriptomic_benchmark/run_info.json": "efe31440a1fba25bc80665f48b09be529054829ef6d2ee723f48314e6712696d",
    "03_results/learned_similarity_benchmark/run_info.json": "30afcaa182c990f0a80fc4ac0e0a8e766c9e3eca53b0baf569113bce4af41d5f",
    "08_cache/lincs_consensus_unicode/run_info.json": "0b53a64b38c5369ee1e7234b31aff63a6bdc75616b2a37245e231be92aa2571a",
    "01_scripts/07e_pooled_ranking_evaluation.py": "8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239",
    "01_scripts/08b_transcriptomic_benchmark.py": "9ae4706165bd1f304d28e7bb159ab7b2583182010cbebb6f74ac136fcd5ac5ca",
    "01_scripts/08c_learned_similarity_benchmark.py": "8de8b5d4d1323fa5396f9c9e8b09189617c1daa5b1074425eb106ca32dee0398",
}
PLAN = {
    "purpose": "External transportability of the corrected biological ranking; not a clinical response trial.",
    "development": "GSE15852 only, n=43. No external approval/compatibility or outcome metrics used to choose parameters, genes, normalization method, cohort inclusion, or reference sets.",
    "external_cohorts": ["GSE70947", "GSE70905", "TCGA-BRCA"],
    "cohort_family": "GSE70947 and GSE70905 are subcohorts of GSE70951; do not download/count the parent as a third cohort. Audit donor overlap before combining them.",
    "eligibility": "One primary breast tumor and one adjacent solid breast normal from same verified donor; no unpaired normals, reduction mammoplasty, metastases, guessed pairs, or duplicate donors. Resolve technical duplicates using documented QC and prespecified metadata rules before scoring. Unknown treatment timing recorded, not assumed pretreatment.",
    "frozen_biology": "Existing LINCS MCF7 10755 compound universe, DGIdb v3 targets, audited STRING v11 largest connected component and distance definition, degree-matched 1000-draw null, 300-gene module policy from revised workflow; maintain sign orientation and neutral missing proximity after z scaling. Primary fixed prior 0.60/0.20/0.20 with patient-wise z scoring per 07e. No new omics or network version.",
    "harmonization": "Prior to external ranking, inspect provider preprocessing, actual probe/Ensembl mapping and sample pairing. Lock platform-specific measurement-scale conversion and deterministic probe/gene collapse without reference labels. Document original linear-pair contrasts versus external logged contrasts. Restrict or pad unavailable genes only by a prespecified feature-specific rule; document effective gene coverage. Any harmonized variant must also be assessed on development data alone before external results are inspected. No pooled cross-cohort normalization or fitted transform using test patients.",
    "primary_analysis": "Fixed biological prior; evaluate each cohort separately. Report median/mean AUROC, AP, tie-aware early hit recovery; primary coverage-controlled evaluation on the frozen 884 PPI-mapped compounds with 16 shared reference labels if coverage is preserved, full 10755 with 17 labels supplementary. Never silently change candidate universe or score unobserved proximity as measured zero. Reversal-only and frozen donor-pool controls; no assumption that personal scores beat pooled scores.",
    "supervision": "Optional separately reported EN/blend: choose hyperparameters with original 43 patients only; fit donor model on all 43 original profiles, freeze coefficients, normalization, and blend before held-out external scoring. Do not select best LOPO fold or refit on external labels. If harmonization makes this infeasible, report fixed prior as primary and omit supervised transfer rather than tune.",
    "clinical": "Audit measured receptor annotation, treatment and outcome availability. Apply predeclared drug-label rules only when receptor information is adequate; unknowns remain unknown, no treating gene-based proxy as measured IHC. Shared approval recovery is not sensitivity, actual treatment selection, or benefit. Any measured receptor-restricted endpoint or eligible outcome analysis is separate and predefined before scoring.",
    "inference": "No clinical efficacy or broad state-of-the-art superiority claims. Report all eligible cohorts and both favorable and unfavorable comparisons; summarize differences with uncertainty, respecting donor dependence and repeated shared approval labels. No test-driven cohort dropping.",
}
GDC_URL = "https://api.gdc.cancer.gov/files"
GDC_FILTER = {"op":"and","content":[
    {"op":"in","content":{"field":"cases.project.project_id","value":["TCGA-BRCA"]}},
    {"op":"in","content":{"field":"data_category","value":["Transcriptome Profiling"]}},
    {"op":"in","content":{"field":"data_type","value":["Gene Expression Quantification"]}},
    {"op":"in","content":{"field":"experimental_strategy","value":["RNA-Seq"]}},
    {"op":"in","content":{"field":"analysis.workflow_type","value":["STAR - Counts"]}},
    {"op":"in","content":{"field":"access","value":["open"]}},
]}
GDC_FIELDS = ",".join([
    "file_id","file_name","file_size","md5sum","access","data_type","data_category",
    "experimental_strategy","analysis.workflow_type","cases.case_id","cases.submitter_id",
    "cases.project.project_id","cases.samples.sample_id","cases.samples.submitter_id",
    "cases.samples.sample_type","associated_entities.entity_submitter_id",
    "associated_entities.entity_type","associated_entities.entity_id",
])
BAR = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2}[A-Z])(?:-|$)")

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def json_out(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

def tsv(path,rows,fields):
    with Path(path).open("w",encoding="utf-8",newline="") as fp:
        wr=csv.DictWriter(fp,fieldnames=fields,delimiter="\t",extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

def request_retry(request, handler, retries=3):
    for i in range(retries):
        try:
            with urlopen(request, timeout=90) as res:
                return handler(res)
        except Exception as exc:
            print(f"Request attempt {i+1}/{retries} failed: {exc}",flush=True)
            if i==retries-1: raise
            time.sleep(3*(i+1))

def freeze_development(out):
    actual={}
    for name,expected in PIN.items():
        p=ROOT/name
        require(p.is_file(),f"Missing verified development file: {p}")
        digest=sha(p)
        require(digest==expected,f"Development hash changed: {p}; stop and review, do not bypass.")
        actual[name]=digest
    obj=dict(status="FROZEN_PROPOSAL_BEFORE_EXTERNAL_SCORING",
             utc=dt.datetime.now(dt.timezone.utc).isoformat(),development_pins=actual,
             plan=PLAN,script_sha256=sha(__file__),
             note="Protocol decisions requiring metadata/QC details will be finalized before any external ranking or label-based metrics; no fitted transfer model is claimed by this provenance snapshot.")
    json_out(out/"development_freeze.json",obj)
    print("Development provenance verified — 8 pinned artifacts.",flush=True)

def matrix_url(gse,platform_suffix=""):
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{gse[:-3]}nnn/{gse}/matrix/{gse}{platform_suffix}_series_matrix.txt.gz"

def read_header(response):
    # Stream until the boundary before expression values; only a small
    # compressed prefix is read, not the whole file.
    data=[]; n=0
    with gzip.GzipFile(fileobj=response) as gz:
        for line in gz:
            data.append(line); n+=len(line)
            require(n<=12*1024*1024,"Unexpectedly large GEO metadata header")
            if line.strip().lower()==b"!series_matrix_table_begin":
                return b"".join(data)
    raise RuntimeError("No Series Matrix data boundary found")

def parse_header(raw,gse,platform):
    text=raw.decode("utf-8-sig",errors="strict")
    reader=csv.reader(io.StringIO(text),delimiter="\t")
    rows=[]; series=[]
    for x in reader:
        if not x: continue
        key=x[0].strip()
        if key.startswith("!Sample_"):rows.append((key[8:],x[1:]))
        if key.startswith("!Series_"):series.append((key[8:],x[1:]))
    accession=[v for k,v in rows if k=="geo_accession"]
    require(len(accession)==1,"Expected one GEO sample accession row")
    ids=accession[0]; n=len(ids)
    require(n>0 and len(set(ids))==n and all(re.fullmatch(r"GSM\d+",v) for v in ids),"Invalid GEO sample IDs")
    fields={}; counts=collections.Counter(); chars=collections.Counter()
    for k,v in rows:
        require(len(v)==n,f"Metadata field width mismatch: {gse} {k}")
        counts[k]+=1
        name=k if counts[k]==1 else f"{k}_{counts[k]}"
        fields[name]=v
        if k.startswith("characteristics"):
            for value in v:
                if ":" in value:
                    chars[value.split(":",1)[0].strip().lower()]+=1
    require("platform_id" in fields and set(fields["platform_id"])=={platform},"GEO platform mismatch")
    require("title" in fields,"GEO titles missing")
    out=[dict(cohort=gse,sample_id=ids[i],**{k:v[i] for k,v in fields.items() if k!="geo_accession"}) for i in range(n)]
    return out,dict(n_sample_records=n,platform=platform,characteristic_key_occurrences=dict(sorted(chars.items())),
                    sample_fields=list(fields),series_metadata=[{"key":k,"values":v} for k,v in series])

def geo(out,gse,spec):
    urls=[matrix_url(gse),matrix_url(gse,"-"+spec["platform"])]
    err=None
    for url in urls:
        print(f"Reading header: {url}",flush=True)
        try:
            raw=request_retry(Request(url,headers={"User-Agent":"JBHI-revision-metadata-audit/1.0"}),read_header)
            samples,meta=parse_header(raw,gse,spec["platform"])
            break
        except Exception as e:
            err=e
    else: raise RuntimeError(f"Could not obtain {gse} header: {err}")
    h=out/(gse+"_header.txt")
    h.write_bytes(raw)
    tsv(out/(gse+"_samples.tsv"),samples,list(samples[0]))
    meta.update(source_url=url,reported_pairs=spec["reported_pairs"],reported_samples=spec["reported_samples"],
                record_count_matches_geo_report=(meta["n_sample_records"]==spec["reported_samples"]),
                header_sha256=sha(h),pair_verification="Pending actual metadata review; no automatic GEO pairing.",
                sample_title_examples=[r["title"] for r in samples[:8]])
    json_out(out/(gse+"_metadata.json"),meta)
    print(gse,meta["n_sample_records"],"sample records; metadata keys:",list(meta["characteristic_key_occurrences"]),flush=True)
    return {k:v for k,v in meta.items() if k!="series_metadata"}

def gdc_request():
    payload=dict(filters=GDC_FILTER,fields=GDC_FIELDS,format="JSON",size=500,sort="file_id:asc")
    offset=0; all_hits=[]; page_data=[]
    while True:
        query={**payload,"from":offset}
        body=json.dumps(query).encode()
        req=Request(GDC_URL,data=body,headers={"Content-Type":"application/json","User-Agent":"JBHI-revision-metadata-audit/1.0"},method="POST")
        try:
            raw=request_retry(req,lambda r:r.read())
        except Exception:
            # GET fallback for environments blocking JSON POST.
            params={**query,"filters":json.dumps(query["filters"])}
            req=Request(GDC_URL+"?"+urlencode(params),headers={"User-Agent":"JBHI-revision-metadata-audit/1.0"})
            raw=request_retry(req,lambda r:r.read())
        data=json.loads(raw)["data"]; hits=data["hits"]; page=data["pagination"]
        require(isinstance(hits,list),"Invalid GDC file results")
        if page_data: require(page["total"]==page_data[0]["pagination"]["total"],"GDC result total changed mid-query")
        all_hits.extend(hits)
        page_data.append(data)
        print(f"GDC metadata {len(all_hits)}/{page['total']}",flush=True)
        if len(all_hits)>=page["total"]:break
        require(len(hits)>0,"Empty partial GDC page")
        offset+=len(hits)
    require(len(all_hits)>0 and len(all_hits)==page["total"],"GDC count discrepancy")
    require(len({h["file_id"] for h in all_hits})==len(all_hits),"Duplicate GDC file UUID")
    return all_hits,page_data,payload

def sample_barcode(s):
    m=BAR.match(str(s).upper())
    return (m.group(1),m.group(2)) if m else None

def resolve_gdc(hit):
    rec={k:hit.get(k,"") for k in ("file_id","file_name","file_size","md5sum","access","experimental_strategy","data_type")}
    rec.update(case_id="",case_submitter_id="",sample_id="",sample_submitter_id="",sample_type="",role="",status="")
    ent=hit.get("associated_entities",[])
    eids=[str(e.get("entity_submitter_id","")) for e in ent]
    rec["entity_barcodes"]=";".join(eids)
    cases=hit.get("cases",[])
    if len(cases)!=1:
        rec["status"]="review_case_count";return rec
    c=cases[0]; rec.update(case_id=c.get("case_id",""),case_submitter_id=c.get("submitter_id",""))
    if c.get("project",{}).get("project_id")!="TCGA-BRCA":
        rec["status"]="review_project";return rec
    if not (hit.get("access")=="open" and hit.get("experimental_strategy")=="RNA-Seq"
            and hit.get("data_type")=="Gene Expression Quantification"
            and hit.get("analysis",{}).get("workflow_type")=="STAR - Counts"):
        rec["status"]="review_file_type";return rec
    samples=c.get("samples",[])
    rec["linked_samples"]=";".join(str(s.get("submitter_id","")) for s in samples)
    matches={x for x in map(sample_barcode,eids) if x is not None}
    if len(matches)!=1:
        rec["status"]="review_missing_or_ambiguous_file_entity_barcode";return rec
    barcode=next(iter(matches))
    linked=[s for s in samples if sample_barcode(s.get("submitter_id",""))==barcode]
    if len(linked)!=1 or barcode[0]!=rec["case_submitter_id"]:
        rec["status"]="review_file_sample_link";return rec
    s=linked[0]; rec.update(sample_id=s.get("sample_id",""),sample_submitter_id=s.get("submitter_id",""),sample_type=s.get("sample_type",""))
    code=barcode[1][:2]
    expected={"01":("Primary Tumor","tumor"),"11":("Solid Tissue Normal","normal")}
    if code not in expected:
        rec["status"]="exclude_nonprimary_or_nonsolidnormal";return rec
    typ,role=expected[code]
    if rec["sample_type"]!=typ or not rec["case_id"] or not rec["sample_id"]:
        rec["status"]="review_type_or_uuid_mismatch";return rec
    rec.update(status="barcode_and_sample_type_agree",role=role)
    return rec

def pair_inventory(rows):
    by=collections.defaultdict(lambda:{"tumor":[],"normal":[]})
    for r in rows:
        if r["status"]=="barcode_and_sample_type_agree":
            by[r["case_submitter_id"]][r["role"]].append(r)
    out=[]
    for pid,g in sorted(by.items()):
        t,n=g["tumor"],g["normal"]
        if not t or not n:continue
        ids={r["case_id"] for r in t+n}
        status=("review_case_uuid_conflict" if len(ids)!=1 else
                "one_file_each_candidate" if len(t)==len(n)==1 else "review_multiple_files")
        out.append(dict(patient_id=pid,case_uuids=";".join(sorted(ids)),n_tumor_files=len(t),n_normal_files=len(n),
                   tumor_samples=";".join(sorted({r["sample_submitter_id"] for r in t})),
                   normal_samples=";".join(sorted({r["sample_submitter_id"] for r in n})),
                   tumor_file_ids=";".join(sorted(r["file_id"] for r in t)),normal_file_ids=";".join(sorted(r["file_id"] for r in n)),status=status))
    return out

def tcga(out):
    hits,pages,payload=gdc_request()
    json_out(out/"TCGA_BRCA_gdc_query.json",dict(url=GDC_URL,params=payload))
    json_out(out/"TCGA_BRCA_gdc_response.json",pages)
    rows=[resolve_gdc(h) for h in hits]
    fields=sorted({k for row in rows for k in row})
    tsv(out/"TCGA_BRCA_file_audit.tsv",rows,fields)
    pairs=pair_inventory(rows)
    pair_fields=["patient_id","case_uuids","n_tumor_files","n_normal_files","tumor_samples","normal_samples","tumor_file_ids","normal_file_ids","status"]
    tsv(out/"TCGA_BRCA_pair_candidates.tsv",pairs,pair_fields)
    status=dict(collections.Counter(r["status"] for r in rows))
    pair_status=dict(collections.Counter(r["status"] for r in pairs))
    info=dict(n_gdc_files=len(rows),file_status=status,n_paired_candidates=len(pairs),
              candidate_status=pair_status,clinical_annotations="Not downloaded or verified",
              note="File/sample concordance is a metadata check, not final eligibility or histological normality. Do not pick duplicate files arbitrarily.")
    json_out(out/"TCGA_BRCA_metadata.json",info)
    print("TCGA metadata candidate counts:",json.dumps(info,indent=2),flush=True)
    return info

def self_test():
    raw=b'!Series_title\t"fixture"\n!Sample_geo_accession\t"GSM1"\t"GSM2"\n!Sample_title\t"tissue 1"\t"tissue 2"\n!Sample_platform_id\t"GPL13607"\t"GPL13607"\n!Sample_characteristics_ch1\t"ER: positive"\t"ER: unknown"\n!Sample_characteristics_ch1\t"tissue: tumor"\t"tissue: normal"\n!series_matrix_table_begin\nID_REF\tGSM1\tGSM2\n1\t55\t88\n'
    h=read_header(io.BytesIO(gzip.compress(raw)))
    require(b"ID_REF" not in h,"Expression data read into output header")
    s,info=parse_header(h,"GSE70947","GPL13607")
    require(len(s)==2 and s[1]["characteristics_ch1_2"]=="tissue: normal","Repeated sample field parse failed")
    def fake(role,fileid):
        code,typ=("01A","Primary Tumor") if role=="tumor" else ("11A","Solid Tissue Normal")
        pid="TCGA-AA-1234";bid=pid+"-"+code
        return dict(file_id=fileid,access="open",experimental_strategy="RNA-Seq",data_type="Gene Expression Quantification",analysis={"workflow_type":"STAR - Counts"},
             cases=[dict(case_id="caseA",submitter_id=pid,project={"project_id":"TCGA-BRCA"},
                         samples=[dict(sample_id="s"+code,submitter_id=bid,sample_type=typ)])],
             associated_entities=[{"entity_submitter_id":bid+"-01R-1234-01"}])
    x=resolve_gdc(fake("tumor","f1"));y=resolve_gdc(fake("normal","f2"))
    require(x["role"]=="tumor" and y["role"]=="normal","TCGA linkage test failed")
    require(pair_inventory([x,y])[0]["status"]=="one_file_each_candidate","Pair inventory test failed")
    require(pair_inventory([x,y,resolve_gdc(fake("normal","f3"))])[0]["status"]=="review_multiple_files","Duplicate test failed")
    bad=fake("tumor","f4");bad["cases"][0]["samples"][0]["sample_type"]="Solid Tissue Normal"
    require(resolve_gdc(bad)["status"]=="review_type_or_uuid_mismatch","Type-conflict exclusion failed")
    bad=fake("tumor","f5");bad["associated_entities"]=[]
    require(resolve_gdc(bad)["status"].startswith("review_"),"Missing link accepted")
    print("SELF-TEST PASS — metadata boundary, repeated GEO fields, TCGA barcode/type matching, missing links, duplicate-file review.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"09_external"/"01_metadata")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test:return
    require(not a.out.exists() or not any(a.out.iterdir()),"Audit output already exists. Preserve it; use --out with a new empty directory.")
    a.out.mkdir(parents=True,exist_ok=True)
    freeze_development(a.out)
    summaries={}; errors={}
    for name,spec in GEO.items():
        try:summaries[name]=geo(a.out,name,spec)
        except Exception as e:
            errors[name]=str(e); print("ACQUISITION FAILED",name,str(e),flush=True)
    try:summaries["TCGA-BRCA"]=tcga(a.out)
    except Exception as e:
        errors["TCGA-BRCA"]=str(e);print("ACQUISITION FAILED TCGA-BRCA",str(e),flush=True)
    run=dict(status="METADATA_READY_FOR_REVIEW" if not errors else "PARTIAL_METADATA_REVIEW_REQUIRED",
             utc=dt.datetime.now(dt.timezone.utc).isoformat(),script_sha256=sha(__file__),command=sys.argv,
             python=platform.python_version(),sources=summaries,errors=errors,
             output_sha256={x.name:sha(x) for x in sorted(a.out.iterdir()) if x.is_file()},
             limitations=["No expression values retained or rankings computed.",
                           "GEO reported pair numbers not yet confirmed by patient IDs.",
                           "TCGA candidate pairs not final QC-passed cohort.",
                           "No measured receptor or drug response availability inferred."])
    json_out(a.out/"run_info.json",run)
    print(json.dumps(run,indent=2,ensure_ascii=False),flush=True)
    print("STEP 09a — "+run["status"]+"; send the metadata archive for inspection.",flush=True)
    if errors:sys.exit(2)

if __name__=="__main__":
    main()
