"""JBHI-03838-2026 — 08b: matched transcriptomic connectivity benchmark.

Prepare original MCF7 drug consensus vectors using bounded-memory HDF5 reads;
validate against ALL archived negative-cosine scores before computing any new
rank-based scores. Use 07e frozen predictions, candidate sets and endpoints.
Run from the project root. No downloads or edits to historical data.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import rankdata, wilcoxon

ROOT = Path("major_revision")
LINCS = Path("data/lincs")
N_PATIENTS, N_GENES, N_DRUGS, N_SIGS = 43, 977, 10755, 29312
ROW_SHA = "75e98c00821863d4acab7c44e015477139280ab7032c6823a39a21bc0a6de498"
AXIS_SHA = "4cef0d0476edfd7e0a6f102e9e4755443e1d7471ebc49050a1dd3986f51facd2"
NETWORK_RUN_SHA = "de28a16d33b95761af19e707355589c6569314837f01625da95b41ccd9248d74"
RANKING_RUN_SHA = "a0e3debaf001d22aa969eeddee3c2587d4792299985b73e17b95e142a2e8d3bf"
E_SHA = "8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239"
ORIG_SHA = "af4fd6e3bd0719039b2129226df48f72377e2a257a35de4312f2c9c6b676a871"
COS_TOL = 2e-6  # preset numerical tolerance for archived float32 calculations
QUERY_K = 150
METHODS = ("cmap_unweighted_ks", "l1000_weighted_ks", "spearman_reversal")
SOURCES = [
    "Lamb et al., Science (2006), doi:10.1126/science.1132939 (adapted unweighted bidirectional KS)",
    "Subramanian et al., Cell (2017), doi:10.1016/j.cell.2017.10.049 (adapted raw weighted connectivity score, not NCS or tau)",
]
LIMITS = [
    "Same historical MCF7 compound consensus (mean of L2-normalized signatures, then L2 normalization); rank-based baselines are adapted to compound consensus profiles, not original instance-level CMap/CLUE pipelines.",
    "Queries and reference ranks use the same 957 observed GEO/LINCS landmark genes. Historical cosine parity uses all 977 mapped LINCS genes with missing GEO genes padded with zero, exactly as original. Query sets contain at most 150 positive and 150 negative paired differences, selected without labels.",
    "Raw KS/WTCS scores are sign-reversed for prioritization; no Touchstone normalization, tau, cross-cell-line aggregation, or significance claims for individual connections. Equal reference values use deterministic alphabetical gene order; Spearman uses average ranks. If all weights in a gene set are zero, that set uses unit weights; constant drug profiles receive neutral connectivity scores.",
    "The benchmark does not establish superiority to clinical response models. Shared reference labels represent approvals, not observed patient responses; 28 patients are evaluable for the 10-drug receptor-proxy endpoint.",
    "Frozen 07e prior, EN and blend are not retuned. Paired tests are exploratory due to shared labels, overlapping LOPO folds and small cohort. Holm adjustment is within this new comparison family.",
    "Compressed source was not byte-hashed in 2025; current byte hash and metadata are recorded and functional equivalence is required against all 43 archived reversal vectors, not assumed from file name alone.",
]

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)

def normalize_rows(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(x).all(), "Nonfinite signature values")
    return x / np.where(n > 0, n, 1.)

def clean_id(s):
    return re.sub(r":[-+]?\d+(?:\.\d+)?$", "", str(s))

def catalog(sig, pert):
    # Match archived 03_lincs_reversal_cosine_v5 metadata logic exactly.
    s = pd.read_csv(sig, sep="\t", low_memory=False)
    p = pd.read_csv(pert, sep="\t", low_memory=False)
    if "pert_type" in s:
        s = s[s.pert_type.astype(str).str.lower().eq("trt_cp")]
    require("cell_id" in s, "Missing cell_id")
    s = s[s.cell_id.astype(str).str.upper().eq("MCF7")].copy()
    if "pert_iname" not in s:
        if "pert_id" in s and {"pert_id","pert_iname"} <= set(p):
            s = s.merge(p[["pert_id","pert_iname"]], on="pert_id", how="left")
        elif "pert_id" in s:
            s["pert_iname"] = s.pert_id.astype(str)
        else:
            s["pert_iname"] = s.sig_id.astype(str)
    for c in ("sig_id","pert_iname","cell_id"):
        require(c in s, f"Missing metadata field {c}")
        s[c] = s[c].astype(str)
    s["sig_id"] = s.sig_id.map(clean_id)
    return s[["sig_id","pert_iname","cell_id"]].dropna().drop_duplicates("sig_id").set_index("sig_id")

def decode_ids(arr):
    return np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.asarray(arr).ravel()])

def map_axis(row_ids, gi):
    c = {n.lower(): n for n in gi}
    symbol = c.get("pr_gene_symbol") or c.get("gene_symbol")
    require(symbol is not None and "pr_gene_id" in c, "Landmark annotation columns missing")
    # Original loader inferred types before string conversion.
    gi = gi[[symbol, c["pr_gene_id"]]].astype(str)
    mapping = gi.drop_duplicates(c["pr_gene_id"]).set_index(c["pr_gene_id"])[symbol].to_dict()
    seen = set(); ix = []; genes = []
    for i, r in enumerate(row_ids):
        g = mapping.get(r)
        if g is not None and g not in seen:
            seen.add(g); ix.append(i); genes.append(g)
    return np.asarray(ix, dtype=int), np.asarray(genes, dtype=str)

def aggregate(ds, row_idx, chosen, drug_idx, weights, n_drugs, transposed, block=256):
    """Only bounded contiguous signature blocks are read.

    Original pandas selection repeats a cleaned signature ID once per
    occurrence in its group. Weight each physical occurrence by that
    multiplicity to reproduce the historical mean if collisions exist.
    """
    sums = np.zeros((n_drugs, len(row_idx)), float)
    counts = np.zeros(n_drugs, float)
    n_rows_read = 0
    groups = chosen // block
    cuts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    for step, (i,j) in enumerate(zip(cuts[:-1],cuts[1:])):
        ids = chosen[i:j]
        # Read contiguous slab in stored orientation, then subset 977 genes.
        lo, hi = int(ids[0]), int(ids[-1])+1
        if transposed:
            v = np.asarray(ds[lo:hi, :])[ids-lo][:,row_idx]
        else:
            v = np.asarray(ds[:, lo:hi])[:,ids-lo][row_idx,:].T
        v = normalize_rows(v)
        np.add.at(sums, drug_idx[i:j], v*weights[i:j,None])
        np.add.at(counts, drug_idx[i:j], weights[i:j])
        n_rows_read += len(ids)
        if step % 150 == 0 or j == len(chosen):
            print(f"MCF7 extraction {n_rows_read}/{len(chosen)}", flush=True)
    require((counts > 0).all(), "Empty compound aggregate")
    return normalize_rows(sums/counts[:,None])

def decompress(source, scratch):
    """One streaming pass; never overwrite existing GCTX or delete user data."""
    scratch.mkdir(parents=True, exist_ok=True)
    dest = scratch / "08b_temporary_level5.gctx"
    require(not dest.exists(), f"Temporary GCTX exists: {dest}. Inspect it; use a fresh --scratch if needed.")
    min_free = 473647*12328*4 + 2*1024**3
    free = shutil.disk_usage(scratch).free
    require(free >= min_free, f"Temporary extraction needs about {min_free/1024**3:.1f} GiB free; currently {free/1024**3:.1f} GiB. Supply --scratch on another drive or an existing --gctx uncompressed file.")
    print(f"Streaming compressed Level5 once to temporary GCTX ({free/1024**3:.1f} GiB free)", flush=True)
    h = hashlib.sha256(); written = 0; checkpoint = 2*1024**3
    created = False
    try:
        with gzip.open(source,"rb") as inp, dest.open("xb") as out:
            created = True
            while True:
                b = inp.read(16*1024**2)
                if not b: break
                out.write(b); h.update(b); written += len(b)
                if written >= checkpoint:
                    print(f"Decompressed {written/1024**3:.1f} GiB", flush=True)
                    checkpoint += 2*1024**3
        require(written>0, "Empty uncompressed GCTX")
    except BaseException:
        if created: dest.unlink(missing_ok=True)
        raise
    return dest, h.hexdigest()

def load_frozen(a):
    """Validate exact benchmark provenance and collect untouched sources."""
    hashes = {}
    def record(f):
        f = Path(f); k = str(f)
        if k not in hashes: hashes[k] = sha(f)
        return hashes[k]
    def pinned(f, h):
        require(record(f)==h, f"Hash mismatch: {f}")
    pinned(a.network/"run_info.json", NETWORK_RUN_SHA)
    ni=read_json(a.network/"run_info.json")
    pinned(a.ranking/"run_info.json",RANKING_RUN_SHA)
    ri=read_json(a.ranking/"run_info.json")
    pinned(a.e_script,E_SHA)
    require(ni["status"]==ri["status"]=="PASS", "Frozen run not complete")
    require(ni["patients"]==43 and ri["n_patients"]==43,"Wrong frozen cohort")
    known = {k.replace("\\","/").split("/")[-1]:v for k,v in ni["input_sha256"].items()}
    pc=a.features/"profile_checks.csv"
    pinned(pc,known["profile_checks.csv"])
    checks=pd.read_csv(pc).set_index("profile")
    ids=sorted(k.split("__")[0] for k in checks.index if k.endswith("__individual"))
    require(len(ids)==43,"Wrong profile count")
    pinned(a.pooled/"mapped_lincs_axis.tsv",AXIS_SHA)
    pinned(a.pooled/"gctx_row_ids.tsv",ROW_SHA)
    axis=pd.read_csv(a.pooled/"mapped_lincs_axis.tsv",sep="\t",dtype=str,keep_default_na=False).gene.to_numpy()
    row_ids=pd.read_csv(a.pooled/"gctx_row_ids.tsv",sep="\t",dtype=str,keep_default_na=False).row_id.to_numpy()
    require(len(axis)==977 and len(set(axis))==977 and len(row_ids)==12328,"Axis size mismatch")
    c=read_json(a.pooled/"run_info.json");record(a.pooled/"run_info.json")
    require(c["status"]=="PASS" and c["axis_sha256"]==AXIS_SHA and c["row_id_sha256"]==ROW_SHA and c["geo_overlap"]==957,"07c provenance mismatch")
    require(hashlib.sha256(a.original.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==ORIG_SHA,"Historical LINCS script mismatch")
    record(a.original)
    # Confirm gene metadata against 07c; its key may contain Windows separators.
    ci={k.replace("\\","/").split("/")[-1]:v for k,v in c["inputs_sha256"].items()}
    pinned(a.gene_info,ci[a.gene_info.name])
    for f in (a.sig_info,a.pert_info): record(f)
    Y=[]; R=[]; names=None; mapped=None; common=None
    for pid in ids:
        f=a.degs/f"DEGs_{pid}.tsv";pinned(f,known[f.name])
        d=pd.read_csv(f,sep="\t",keep_default_na=False)
        cols={k.lower():k for k in d.columns}
        x=d.set_index(cols["gene"])[cols["logfc"]].astype(float)
        require(len(x)==13099 and x.index.is_unique and np.isfinite(x).all(),"Invalid DEG file")
        present=np.isin(axis,x.index)
        if common is None: common=present
        require(np.array_equal(common,present) and common.sum()==957,"Common gene axis mismatch")
        Y.append(x.reindex(axis).fillna(0).to_numpy())
        f=a.features/f"features_{pid}__individual.parquet";pinned(f,checks.loc[pid+"__individual","feature_sha256"])
        fr=pd.read_parquet(f).sort_values("drug").reset_index(drop=True)
        if names is None: names=fr.drug.to_numpy(dtype=str); mapped=fr.prox_z.notna().to_numpy()
        require(len(fr)==N_DRUGS and fr.drug.is_unique and np.array_equal(names,fr.drug) and np.array_equal(mapped,fr.prox_z.notna()), "Candidate coverage mismatch")
        R.append(fr.reversal_score.to_numpy(float))
    require(mapped.sum()==884,"Expected 884 network-mapped drugs")
    return dict(ids=ids,genes=axis,row_ids=row_ids,X=np.stack(Y),R=np.stack(R),names=names,mapped=mapped,common=common,hashes=hashes,record=record,pinned=pinned,ranking=ri,pooled=c,network=ni)

def check_cosine(D, frozen):
    require(D.shape==(N_DRUGS,N_GENES) and np.isfinite(D).all(),"Bad consensus matrix")
    pred=-(normalize_rows(frozen["X"])@D.T)
    err=np.abs(pred-frozen["R"])
    rec=pd.DataFrame(dict(patient=frozen["ids"],max_abs_error=err.max(axis=1),mean_abs_error=err.mean(axis=1)))
    return rec, float(err.max())

def prepare(a, f):
    cache=a.cache
    cache.mkdir(parents=True,exist_ok=True)
    manifest=cache/"run_info.json"
    npz=cache/"compound_consensus.npz"
    if manifest.exists():
        m=read_json(manifest)
        require(m["status"]=="PASS" and m["script_sha256"]==sha(Path(__file__)),"Cache script differs; use fresh --cache")
        require(m["validation_input_sha256"]==f["hashes"],"Cache validation inputs changed")
        for name,h in m["output_sha256"].items():
            require(sha(cache/name)==h,f"Consensus cache hash mismatch: {name}")
        with np.load(npz,allow_pickle=False) as q:
            D=q["consensus"]
            require(np.array_equal(q["genes"],f["genes"]) and np.array_equal(q["drugs"],f["names"]),"Cache axis mismatch")
        rec,err=check_cosine(D,f)
        require(err<=COS_TOL,"Cached cosine parity failed")
        print("Reused verified compound matrix; maximum cosine difference:",err,flush=True)
        return D,m
    require(not npz.exists(),"Uncertified cache exists; use a fresh --cache or inspect the failed run")
    import h5py
    source=a.gctx
    if source is None:
        plain=LINCS/"GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx"
        source=plain if plain.is_file() else Path(str(plain)+".gz")
    require(source.is_file(),f"Missing local Level5 file: {source}")
    is_gz=source.name.lower().endswith(".gz")
    if is_gz:
        require(source.stat().st_size==f["pooled"]["source_gctx"]["size_bytes"],"Compressed source size differs from 07c")
    print("Hashing source:",source,flush=True)
    source_hash=sha(source)
    raw=source; temp=False
    start=time.time()
    if is_gz:
        raw,raw_hash=decompress(source,a.scratch or cache)
        temp=True
    else:
        raw_hash=source_hash
    try:
        with h5py.File(raw,"r") as h:
            for prefix in ("0/",""):
                if prefix+"META/ROW/id" in h: break
            rows=decode_ids(h[prefix+"META/ROW/id"])
            cols=decode_ids(h[prefix+"META/COL/id"])
            require(np.array_equal(rows,f["row_ids"]) and len(cols)==473647 and len(set(cols))==len(cols),"GCTX ID-axis mismatch")
            ix,genes=map_axis(rows,pd.read_csv(a.gene_info,sep="\t",low_memory=False))
            require(np.array_equal(genes,f["genes"]),"Landmark mapping differs from 07c")
            cat=catalog(a.sig_info,a.pert_info)
            cleaned=np.asarray([clean_id(v) for v in cols])
            choose=np.flatnonzero(np.isin(cleaned,cat.index))
            require(len(choose)==N_SIGS,f"Expected {N_SIGS} MCF7 signatures, obtained {len(choose)}")
            labels=cat.loc[cleaned[choose],"pert_iname"].to_numpy(dtype=str)
            require(np.array_equal(np.unique(labels),f["names"]),"Reconstructed compound IDs differ from frozen candidate set")
            di=np.searchsorted(f["names"],labels)
            _,inv,count=np.unique(cleaned[choose],return_inverse=True,return_counts=True)
            weight=count[inv].astype(float)
            sig_manifest=pd.DataFrame(dict(gctx_column_index=choose,original_sig_id=cols[choose],clean_sig_id=cleaned[choose],drug=labels,historical_repeat_weight=weight.astype(int)))
            sig_manifest.to_csv(cache/"signature_manifest.csv.gz",index=False,compression={"method":"gzip","mtime":0})
            ds=h[prefix+"DATA/0/matrix"]
            require(ds.shape in [(473647,12328),(12328,473647)],f"Unexpected GCTX matrix shape: {ds.shape}")
            D=aggregate(ds,ix,choose,di,weight,N_DRUGS,ds.shape==(473647,12328))
        rec,err=check_cosine(D,f)
        rec.to_csv(cache/"cosine_parity.csv",index=False)
        print("Maximum reconstructed vs archived cosine difference:",err,flush=True)
        require(err<=COS_TOL,"Historical cosine parity failed; inspect cosine_parity.csv. Do NOT run benchmark.")
        tmp=npz.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez_compressed(out,consensus=D,genes=f["genes"],drugs=f["names"])
        os.replace(tmp,npz)
        m=dict(status="PASS",scope="Historical MCF7 compound consensus reconstruction only",n_signatures=N_SIGS,n_drugs=N_DRUGS,n_genes=N_GENES,n_common_genes=957,
               n_clean_id_duplicates=int((weight>1).sum()),max_cosine_error=err,cosine_tolerance=COS_TOL,n_patients_verified=43,
               source=str(source),source_size=source.stat().st_size,source_sha256=source_hash,uncompressed_sha256=raw_hash,
               temporary_gctx_used=temp,elapsed_seconds=time.time()-start,script_sha256=sha(Path(__file__)),command=sys.argv,
               validation_input_sha256=f["hashes"].copy(),output_sha256={p.name:sha(p) for p in (npz,cache/"cosine_parity.csv",cache/"signature_manifest.csv.gz")},
               versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,h5py=h5py.__version__),limitations=LIMITS)
        write_json(manifest,m)
        print(json.dumps({k:v for k,v in m.items() if k!="validation_input_sha256"},indent=2),flush=True)
        return D,m
    finally:
        if temp:
            raw.unlink(missing_ok=True)

def es_from_hits(pos, hit_weights, n_genes):
    """Exact signed maximum excursion of GSEA running sum.
    pos: sorted zero-based hit ranks, shape (n_drugs, query_size).
    maxima occur immediately after hits, minima immediately before hits.
    """
    k=pos.shape[1]
    require(0<k<n_genes,"Invalid query size")
    w=np.asarray(hit_weights,float); total=w.sum(axis=1,keepdims=True)
    fallback=int((total==0).sum())
    w=np.where(total>0,w,1.)
    cum=np.cumsum(w/w.sum(axis=1,keepdims=True),axis=1)
    miss=(pos-np.arange(k))/(n_genes-k)
    high=(cum-miss).max(axis=1)
    low=(cum-w/w.sum(axis=1,keepdims=True)-miss).min(axis=1)
    return np.where(np.abs(high)>=np.abs(low),high,low),fallback

def connectivity(D,X,genes):
    """Genes must already be sorted alphabetically for stable score ties."""
    n,m=D.shape
    require(m==X.shape[1]==len(genes),"Connectivity axis mismatch")
    order=np.argsort(-D,axis=1,kind="stable")
    rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(m),(n,m)),axis=1)
    dr=rankdata(D,axis=1,method="average")
    dr=normalize_rows(dr-dr.mean(axis=1,keepdims=True))
    pr=rankdata(X,axis=1,method="average")
    pr=normalize_rows(pr-pr.mean(axis=1,keepdims=True))
    require(np.all(np.std(X,axis=1)>0),"Constant patient profile")
    constant=np.std(D,axis=1)==0
    result={k:[] for k in METHODS}; rec=[]
    for i,x in enumerate(X):
        up=np.flatnonzero(x>0); down=np.flatnonzero(x<0)
        up=up[np.argsort(-x[up],kind="stable")[:QUERY_K]]
        down=down[np.argsort(x[down],kind="stable")[:QUERY_K]]
        require(len(up)>0 and len(down)>0,"No signed up/down query")
        sides=[]
        for query in (up,down):
            r=rank[:,query]
            si=np.argsort(r,axis=1,kind="stable")
            positions=np.take_along_axis(r,si,axis=1)
            weights=np.take_along_axis(np.abs(D[:,query]),si,axis=1)
            u,_=es_from_hits(positions,np.ones_like(weights),m)
            w,fb=es_from_hits(positions,weights,m)
            sides.append((u,w,fb))
        u1,w1,fb1=sides[0];u2,w2,fb2=sides[1]
        # Similarity = opposite-sign ES difference /2; negate for reversal.
        result[METHODS[0]].append(np.where(u1*u2<0,-(u1-u2)/2,0.))
        result[METHODS[1]].append(np.where(w1*w2<0,-(w1-w2)/2,0.))
        result[METHODS[2]].append(-(pr[i]@dr.T))
        rec.append(dict(n_up=len(up),n_down=len(down),zero_weight_up=fb1,zero_weight_down=fb2,
                        up_genes=";".join(genes[up]),down_genes=";".join(genes[down])))
    result={k:np.stack(v) for k,v in result.items()}
    for v in result.values(): v[:,constant]=0.
    for r in rec: r["constant_drug_profiles_neutral"]=int(constant.sum())
    require(all(np.isfinite(v).all() and np.max(abs(v))<=1+1e-10 for v in result.values()),"Invalid connectivity scores")
    return result,rec

def self_test():
    # Independent explicit running-sum parity, including all-zero weights.
    rng=np.random.default_rng(42)
    for n in (8,13):
        for k in (1,3,n-1):
            for zero in (False,True):
                pos=np.stack([np.sort(rng.choice(n,k,replace=False)) for _ in range(6)])
                w=rng.uniform(size=pos.shape) if not zero else np.zeros(pos.shape)
                actual,_=es_from_hits(pos,w,n)
                for i in range(len(pos)):
                    a=np.full(n,-1/(n-k)); b=w[i] if not zero else np.ones(k)
                    a[pos[i]]=b/b.sum()
                    v=np.r_[0,np.cumsum(a)]
                    expected=v.max() if abs(v.max())>=abs(v.min()) else v.min()
                    if abs(abs(v.max())-abs(v.min()))<1e-12:
                        require(abs(abs(actual[i])-abs(expected))<1e-12,"ES tie parity failed")
                    else:
                        require(abs(actual[i]-expected)<1e-12,"ES parity failed")
    x=np.array([[-4,-3,-2,-1,1,2,3,4]],float)
    D=np.r_[x,-x]
    scores,_=connectivity(D,x,np.array(list("abcdefgh")))
    for v in scores.values():require(v[0,0]<-.99 and v[0,1]>.99,"Reversal sign failed")
    raw=np.array([[1.,2,3,7],[2,0,1,4],[0,1,1,3],[5,2,2,1],[3,1,0,5.]])
    inds=np.array([0,2,3,4]); gene=np.array([0,2,3]); di=np.array([0,0,1,1]); w=np.array([2.,2,1,1])
    expected=normalize_rows(np.stack([normalize_rows(raw[inds][:,gene])[:2].mean(axis=0),normalize_rows(raw[inds][:,gene])[2:].mean(axis=0)]))
    for a,t in ((raw,True),(raw.T,False)):
        got=aggregate(a,gene,inds,di,w,2,t,block=2)
        require(np.allclose(got,expected,atol=1e-15),"Aggregation orientation failed")
    print("SELF-TEST PASS — explicit running-sum, sign, weighted fallback, two matrix orientations",flush=True)

def evaluate(a,f,D,cache_info):
    out=a.out or ROOT/"03_results"/("transcriptomic_benchmark_pilot" if a.pilot else "transcriptomic_benchmark")
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/"run_info.json").exists(),"Completed output exists; choose fresh --out")
    ix=np.flatnonzero(f["common"])
    ix=ix[np.argsort(f["genes"][ix])]
    use=np.arange(3) if a.pilot else np.arange(43)
    sc,query=connectivity(D[:,ix],f["X"][use][:,ix],f["genes"][ix])
    q=pd.DataFrame(query);q.insert(0,"patient",np.asarray(f["ids"])[use]);q.to_csv(out/"query_sets.csv",index=False)
    frames=[]
    for row,i in enumerate(use):
        frames.append(pd.DataFrame(dict(patient=f["ids"][i],drug=f["names"],**{k:v[row] for k,v in sc.items()})))
    pd.concat(frames,ignore_index=True).to_parquet(out/"connectivity_scores.parquet",index=False)
    outputs=[out/"query_sets.csv",out/"connectivity_scores.parquet"]
    if not a.pilot:
        spec=importlib.util.spec_from_file_location("step07e",a.e_script)
        e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
        ni=f["network"]
        f["pinned"](a.network/"per_patient.csv",ni["output_sha256"]["per_patient.csv"])
        old=pd.read_csv(a.network/"per_patient.csv")
        old=old.set_index(["patient","endpoint","method"])
        ri=f["ranking"];eo={k.replace("\\","/"):v for k,v in ri["output_sha256"].items()}
        rows=[]
        for i,pid in enumerate(f["ids"]):
            for mode in ("shared","compat"):
                fn=f"predictions/{mode}_{pid}.parquet"; path=a.ranking/fn
                f["pinned"](path,eo[fn]);pred=pd.read_parquet(path)
                j=np.searchsorted(f["names"],pred.drug.to_numpy())
                require((j<len(f["names"])).all() and np.array_equal(f["names"][j],pred.drug),"Frozen prediction IDs mismatch")
                y=pred.label.to_numpy(int)
                require(set(np.unique(y))<={0,1} and np.array_equal(f["mapped"][j],pred.ppi_mapped),"Frozen label/coverage mismatch")
                if mode=="shared":
                    require(len(j)==10755 and y.sum()==17 and y[f["mapped"]].sum()==16,"Wrong reference set")
                else:
                    require(len(j)==10 and f["mapped"][j].all(),"Wrong compatibility set")
                scores={k:v[i,j] for k,v in sc.items()}
                scores["reversal_only"]=f["R"][i,j]
                for scope in ("individual","cohort","subgroup"):
                    for meth in ("prior","en","blend"):
                        scores[f"proposed_{scope}_{meth}"]=pred[f"{scope}_{meth}"].to_numpy()
                eps=[("shared_all",np.ones(len(j),bool)),("shared_mapped",f["mapped"][j])] if mode=="shared" else [("compat",np.ones(len(j),bool))]
                for ep,keep in eps:
                    for k,v in scores.items():
                        met=e.metrics(y[keep],v[keep],f["names"][j][keep],mode=="shared")
                        if k not in METHODS:
                            orig=old.loc[(pid,ep,k)]
                            for col in ("auc","ap","hit25","tie_expected_hit25"):
                                if col in met:
                                    require(np.isclose(met[col],orig[col],atol=1e-12,rtol=0,equal_nan=True),f"08a metric parity failed: {pid} {ep} {k} {col}")
                        rows.append(dict(patient=pid,endpoint=ep,method=k,**met))
        df=pd.DataFrame(rows)
        require(len(df)==43*3*13 and not df.duplicated(["patient","endpoint","method"]).any(),"Incomplete result grid")
        require(df[df.endpoint.eq("compat")].groupby("method").auc.count().eq(28).all(),"Compatibility sample mismatch")
        summary=df.groupby(["endpoint","method"]).agg(n_patients=("patient","size"),n_evaluable=("auc","count"),mean_auc=("auc","mean"),median_auc=("auc","median"),mean_ap=("ap","mean"),median_ap=("ap","median")).reset_index()
        for c in ("hit10","hit25","hit50","tie_expected_hit10","tie_expected_hit25","tie_expected_hit50"):
            summary=summary.merge(df.groupby(["endpoint","method"])[c].mean().rename(c).reset_index(),on=["endpoint","method"])
        comp=[]
        for ep,g in df.groupby("endpoint"):
            piv=g.pivot(index="patient",columns="method",values="auc")
            for prop in ("proposed_individual_prior","proposed_individual_blend"):
                for ctrl in METHODS:
                    x=(piv[prop]-piv[ctrl]).dropna().to_numpy()
                    comp.append(dict(endpoint=ep,proposed=prop,comparator=ctrl,n=len(x),mean_delta=float(x.mean()),median_delta=float(np.median(x)),
                                     wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),ties=int((np.abs(x)<=1e-12).sum()),
                                     nominal_p=float(wilcoxon(x).pvalue) if (x!=0).any() else np.nan))
        comp=pd.DataFrame(comp);comp["holm_exploratory"]=e.holm(comp.nominal_p)
        for name,t in (("per_patient.csv",df),("summary.csv",summary),("paired_comparisons.csv",comp)):
            t.to_csv(out/name,index=False);outputs.append(out/name)
        print(summary[["endpoint","method","median_auc","mean_auc","mean_ap","hit25"]].to_string(index=False),flush=True)
    info=dict(status="PASS",scope="3-patient pilot: no evaluation metrics" if a.pilot else "Full same-data transcriptomic benchmark",
              n_patients=len(use),n_drugs=N_DRUGS,n_common_genes=957,max_cosine_error=cache_info["max_cosine_error"],query_k=QUERY_K,
              sources=SOURCES,limitations=LIMITS,command=sys.argv,script_sha256=sha(Path(__file__)),cache_info_sha256=sha(a.cache/"run_info.json"),
              input_sha256=f["hashes"],output_sha256={p.name:sha(p) for p in outputs},versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    write_json(out/"run_info.json",info)
    print(json.dumps({k:v for k,v in info.items() if k!="input_sha256"},indent=2))
    print("CHECKS PASSED — "+("pilot, not full evaluation" if a.pilot else "Step 08b full benchmark"),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--prepare-only",action="store_true")
    g.add_argument("--pilot",action="store_true")
    g.add_argument("--self-test",action="store_true")
    p.add_argument("--network",type=Path,default=ROOT/"03_results/network_benchmark")
    p.add_argument("--ranking",type=Path,default=ROOT/"03_results/pooled_ranking_evaluation")
    p.add_argument("--features",type=Path,default=ROOT/"02_experiments/pooled_proximity_full")
    p.add_argument("--pooled",type=Path,default=ROOT/"02_experiments/pooled_reversal_overlap")
    p.add_argument("--degs",type=Path,default=Path("work/degs_per_patient"))
    p.add_argument("--original",type=Path,default=Path("scripts/03_lincs_reversal_cosine.py"))
    p.add_argument("--e-script",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    p.add_argument("--gene-info",type=Path,default=LINCS/"GSE92742_Broad_LINCS_gene_info_delta_landmark.txt.gz")
    p.add_argument("--sig-info",type=Path,default=LINCS/"GSE92742_Broad_LINCS_sig_info.txt.gz")
    p.add_argument("--pert-info",type=Path,default=LINCS/"GSE92742_Broad_LINCS_pert_info.txt.gz")
    p.add_argument("--gctx",type=Path)
    p.add_argument("--cache",type=Path,default=ROOT/"08_cache/lincs_consensus")
    p.add_argument("--scratch",type=Path,help="Alternate disk for temporary decompressed Level5 file")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    self_test()
    if a.self_test:return
    f=load_frozen(a);D,info=prepare(a,f)
    if a.prepare_only:
        print("CHECKS PASSED — verified historical consensus prepared, no new ranking metrics.",flush=True)
        return
    evaluate(a,f,D,info)

if __name__=="__main__":
    main()
