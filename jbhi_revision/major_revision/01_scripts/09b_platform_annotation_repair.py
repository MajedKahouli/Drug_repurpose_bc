#!/usr/bin/env python3
"""Complete Step 09b after the verified platform-family download failure.
Keep the previous run intact, reuse its hash-verified clinical and pairing files,
and retrieve only the platform SOFT record. No sample expression or rankings.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT=Path("major_revision/09_external")
PARENT_SHA="2dc02e807c43f0d3168a40879fcd29961467a008c7ac2200d9ba63679c3fc7a1"
ORIGINAL_SCRIPT_SHA="2cf2225c453141768153c2432d88e9f408c928d55955305340a725b99b675c7c"
EXPECTED={"GPL4133":45015,"GPL13607":62976}
MAX_BYTES=100*1024*1024

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def extract_platform(stream, dest, platform):
    """Read only the requested platform record through its table-end marker."""
    identity=b"^PLATFORM = "+platform.encode("ascii")
    found=begin=end=False
    n=retained=0
    with dest.open("wb") as out:
        while True:
            line=stream.readline(1024*1024)
            if not line: break
            n+=len(line)
            require(n<=MAX_BYTES,"Platform metadata exceeds safety limit")
            require(len(line)<1024*1024,"Implausibly long SOFT line")
            tag=line.strip()
            if tag.startswith((b"^SAMPLE",b"^SERIES")):
                raise RuntimeError("Sample/series record encountered before complete platform table")
            if tag.startswith(b"^PLATFORM"):
                require(not found and tag==identity,f"Unexpected platform identity: {tag[:100]!r}")
                found=True
            if not found: continue
            out.write(line);retained+=len(line)
            if tag.lower()==b"!platform_table_begin":
                require(not begin,"Duplicate platform table start")
                begin=True
            if tag.lower()==b"!platform_table_end":
                require(begin,"Platform table end without start")
                end=True
                break
    require(found and begin and end,"No complete requested platform SOFT record")
    return {"stream_bytes_inspected":n,"platform_bytes_retained":retained}

def fetch_platform(dest, platform, local=None):
    direct=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={platform}&targ=self&form=text&view=full"
    family=f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{platform[:-3]}nnn/{platform}/soft/{platform}_family.soft.gz"
    tmp=dest.with_suffix(".part")
    attempts=[]
    sources=[(str(local),"local")] if local else [(direct,"platform_only"),(family,"family_prefix_only")]
    for source,kind in sources:
        try:
            print(f"{platform}: {kind}",flush=True)
            if local:
                raw=local.open("rb")
            else:
                req=urllib.request.Request(source,headers={"User-Agent":"research-platform-audit/1.0","Accept-Encoding":"identity"})
                raw=urllib.request.urlopen(req,timeout=90)
            with raw:
                buf=io.BufferedReader(raw)
                with buf:
                    if buf.peek(2)[:2]==b"\x1f\x8b":
                        with gzip.GzipFile(fileobj=buf,mode="rb") as gz:
                            info=extract_platform(gz,tmp,platform)
                    else:
                        info=extract_platform(buf,tmp,platform)
            tmp.replace(dest)
            return {"url_or_local_path":source,"mode":kind,"sha256":sha(dest),
                    "path":str(dest),"previous_failed_attempts":attempts,**info,
                    "note":"Hash is of extracted complete platform SOFT record only; family suffix was not downloaded/hashed."}
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            attempts.append(f"{kind}: {exc}")
    raise RuntimeError("; ".join(attempts))

def load_original(path):
    require(sha(path)==ORIGINAL_SCRIPT_SHA,"Original 09b script hash mismatch")
    spec=importlib.util.spec_from_file_location("original_09b",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,default=ROOT/"02_eligibility")
    p.add_argument("--out",type=Path,default=ROOT/"02_eligibility_v2")
    p.add_argument("--original-script",type=Path,default=Path(__file__).with_name("09b_external_eligibility.py"))
    p.add_argument("--gpl4133",type=Path)
    p.add_argument("--gpl13607",type=Path)
    a=p.parse_args()
    orig=load_original(a.original_script)
    old=a.previous; out=a.out
    require(old.resolve()!=out.resolve(),"Must preserve original run separately")
    require(not out.exists(),"Destination already exists; use a fresh --out")
    require(sha(old/"run_info.json")==PARENT_SHA,"Previous receipt is not the verified 09b upload")
    r=json.loads((old/"run_info.json").read_text(encoding="utf-8"))
    require(r["status"]=="PARTIAL_REVIEW_REQUIRED" and set(r["errors"])==set(EXPECTED),
            "Unexpected prior failure state")
    for name,digest in r["output_sha256"].items():
        require(sha(old/name)==digest,f"Previous output hash mismatch: {name}")
    clinical=old/"raw_reference/TCGA_BRCA_clinicalMatrix.tsv"
    require(sha(clinical)==r["references"]["TCGA_clinical"]["sha256"],"Prior clinical file changed")
    g=orig.read_tsv(old/"frozen_gene_universe.tsv")
    require(g.gene.is_unique and all(set(g[c])<={"True","False"} for c in ("original_gene","lincs_gene","ppi_lcc_gene")),"Invalid frozen gene universe")
    original=set(g.loc[g.original_gene=="True","gene"])
    landmarks=set(g.loc[g.lincs_gene=="True","gene"])
    lcc=set(g.loc[g.ppi_lcc_gene=="True","gene"])
    require(len(landmarks)==977 and len(original&landmarks)==957 and len(lcc)==9823,"Frozen gene coverage mismatch")
    eligible=orig.read_tsv(old/"eligible_pairs.tsv")
    require(eligible.groupby("cohort").size().to_dict()=={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109},"Eligible pair count mismatch")
    require(r["clinical"]["matched_rows"]==109,"Clinical linkage mismatch")
    out.mkdir(parents=True)
    refdir=out/"raw_reference"; refdir.mkdir()
    for name in r["output_sha256"]:
        if name!="platform_coverage.json": shutil.copy2(old/name,out/name)
    shutil.copy2(old/"run_info.json",out/"previous_run_info.json")
    shutil.copy2(clinical,refdir/clinical.name)
    refs=dict(r["references"])
    refs["TCGA_clinical"]=dict(refs["TCGA_clinical"],path=str(refdir/clinical.name),reused_from_verified_run=True)
    errors={}; coverage=[]
    print("Verified previous clinical and all output hashes; 303 provisional patients unchanged.",flush=True)
    for platform,local in (("GPL4133",a.gpl4133),("GPL13607",a.gpl13607)):
        try:
            dest=refdir/(platform+"_platform.soft")
            refs[platform]=fetch_platform(dest,platform,local)
            cov=orig.map_platform(dest,platform,original,landmarks,lcc,out)
            coverage.append(cov)
            require(cov["n_original_lincs_landmarks"]>0 and cov["n_original_ppi_lcc_genes"]>0, "No shared development landmarks or network genes; inspect annotation")
            require(cov["n_features"]==EXPECTED[platform],f"Platform feature count differs from reported sample feature count: {cov['n_features']} vs {EXPECTED[platform]}")
            print(f"{platform}: {cov['n_features']} features; {cov['n_original_lincs_landmarks']}/957 original shared landmarks potentially covered",flush=True)
        except Exception as exc:
            errors[platform]=str(exc)
            print(f"{platform}: REVIEW REQUIRED: {exc}",flush=True)
    orig.write_json(coverage,out/"platform_coverage.json")
    r.update(status="PARTIAL_REVIEW_REQUIRED" if errors else "METADATA_ELIGIBILITY_READY_FOR_REVIEW",
             utc=dt.datetime.now(dt.timezone.utc).isoformat(),references=refs,errors=errors,
             parent_run_info_sha256=PARENT_SHA,original_script_sha256=ORIGINAL_SCRIPT_SHA,
             script_sha256=sha(Path(__file__)),command=sys.argv,
             repair_note="Only platform annotation download changed. All previous clinical/patient/manifest files are unchanged. Exact platform record extracted; no expression matrices retained.",
             output_sha256={x.name:sha(x) for x in sorted(out.iterdir()) if x.is_file()})
    for name,digest in json.loads((old/"run_info.json").read_text(encoding="utf-8"))["output_sha256"].items():
        if name!="platform_coverage.json": require(r["output_sha256"][name]==digest,f"Preserved file changed: {name}")
    orig.write_json(r,out/"run_info.json")
    print(json.dumps({"status":r["status"],"expected_external_pairs":len(eligible),
                      "clinical_rows_matched":109,"platform_coverage":[{k:v for k,v in c.items() if k!="original_lincs_missing"} for c in coverage],
                      "errors":errors},indent=2),flush=True)
    if errors:
        print("PARTIAL — review before expression acquisition.",flush=True); return 2
    print("CHECKS PASSED — Step 09b platform metadata completed; expression quality control still required.",flush=True)
    return 0

if __name__=="__main__":
    sys.exit(main())
