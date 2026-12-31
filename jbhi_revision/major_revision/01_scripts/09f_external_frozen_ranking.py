"""JBHI 09f: score independent paired cohorts using the frozen 09e recipe.
No clinical/receptor/reference labels, AUROC, hits, model fitting or tuning.
Uses the saved 43-donor score as a fixed comparator; an additional comparator
projects the same donor mean to each test pair's available-gene mask only.
Batched, restartable, hash-verified. Run from the project root.
"""
import argparse, gc, hashlib, importlib.util, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("major_revision")
EXT=ROOT/"09_external"
DEV_SHA="3b453e2baf35ba0e182ca6951aff4915b808d03216c2a837deae6489e1f4785a"
STEP09E_SHA="731cac2b1832547ca1854342827b99867e2980cc3834e75d858ad3e9e4e20a03"
HARM_SHA="b97bda362fd02e8aff249f43c43cb7904a0425bc9a62bd506e69ba0d07d284e3"
EXPECTED={"GSE70905":47,"GSE70947":147,"TCGA-BRCA":109}
SEED=20261225
POLICY={
    "primary":"Frozen 09e .60/.20/.20 log individual prior; no EN/refit, no new parameters; 1000 nulls in full run.",
    "pool_primary":"One fixed 43-development-donor mean log contrast, scored in 09e on its 957 common LINCS genes and saved unchanged. Same scores for every external patient, no external expression or labels used to derive it.",
    "pool_sensitivity":"Coverage-matched fixed development mean: mask unavailable genes in the frozen 43-donor mean using only each test pair's observed-gene availability (not its expression values or labels). Recompute module, reversal, proximity and Jaccard with the same frozen 09e formula. This control isolates a major cross-platform coverage difference; it is an additional predeclared sensitivity, not a replacement selected by outcomes.",
    "ablations":"Save raw individual reversal, proximity, overlap and static target count/availability; 09g will evaluate same isolated feature/no-proximity methods as 09e. Standardize over full candidates before mapped evaluation.",
    "batching":"Identical deterministic 07d degree-histogram streams and 09e scoring independent of batching; each batch saves score/features, audit, config hash and file digest. Resume only exact validated batches.",
    "blindness":"No external or drug approval labels read. No ranking quality metrics or selecting weights. External validation measures reference agreement, not proven response. Run 09g only after full score receipt is frozen.",
    "pilot":"Three external pairs (first sorted ID per cohort), with 20 mapped drugs' proximity, for numerical checks only; no valid integrated scores."
}
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(p.read_text(encoding="utf-8"))
def base(k):return str(k).replace(chr(92),"/").split("/")[-1]
def load_module(path,digest,name):
    require(sha(path)==digest,f"Script hash mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def replace_retry(src,dst):
    for i in range(8):
        try:os.replace(src,dst);return
        except PermissionError:
            if i==7:raise
            time.sleep(.3*(i+1))
def write_json(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    replace_retry(tmp,path)
def save_npz(path,**data):
    require(all(np.asarray(v).dtype.kind!="O" for v in data.values()),"Object array prohibited")
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**data)
    with np.load(tmp,allow_pickle=False) as f:
        require(set(f.files)==set(data),"NPZ key mismatch")
        for k,v in data.items():
            a=np.asarray(v);require(np.array_equal(f[k],a,equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(f[k],a),f"NPZ roundtrip mismatch {k}")
    replace_retry(tmp,path)
def mask_pool(pool,external):
    require(np.isfinite(pool).all() and not np.isinf(external).any(),"Invalid contrast in coverage control")
    return np.where(np.isfinite(external),pool,np.nan)
def self_test(step,engine,met,mod):
    step.self_test(engine,met,mod)
    p=np.array([2.,3.,4.,5.]);x=np.array([0.,np.nan,99.,-2.])
    c=mask_pool(p,x)
    require(np.allclose(c,[2.,np.nan,4.,5.],equal_nan=True),"Mask control changed values or used external expression")
    require(np.array_equal(mask_pool(p,np.array([10.,5.,-3.,4.])),p),"Complete mask not identical to donor pool")
    require(np.allclose(c,mask_pool(p,np.array([-100.,np.nan,1.,8.])),equal_nan=True),"Masked pool depends on expression values")
    print("SELF-TEST PASS — coverage-matched control uses observation mask only")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--harm",type=Path,default=EXT/"04_harmonized_signatures")
    ap.add_argument("--development",type=Path,default=EXT/"05_development_evaluation")
    ap.add_argument("--consensus",type=Path,default=ROOT/"08_cache/lincs_consensus_unicode")
    ap.add_argument("--cache",type=Path,default=ROOT/"08_cache/ppi_lcc")
    ap.add_argument("--targets",type=Path,default=Path("data/drug_targets.tsv"))
    ap.add_argument("--ppi",type=Path,default=Path("data/ppi_edges.tsv"))
    ap.add_argument("--step09e",type=Path,default=Path(__file__).with_name("09e_harmonized_development.py"))
    ap.add_argument("--engine",type=Path,default=Path(__file__).with_name("07d_pooled_proximity.py"))
    ap.add_argument("--metrics",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    ap.add_argument("--module-script",type=Path,default=Path(__file__).with_name("09d_prepare_harmonized_signatures_v2.py"))
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    ap.add_argument("--n-null",type=int)
    ap.add_argument("--batch-pairs",type=int,default=64,help="Number of patient pairs per batch (two profiles each).")
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    step=load_module(a.step09e,STEP09E_SHA,"step09e")
    e=load_module(a.engine,step.ENGINE_SHA,"step07d")
    met=load_module(a.metrics,step.METRICS_SHA,"step07e")
    mod=load_module(a.module_script,step.MODULE_SHA,"step09d")
    self_test(step,e,met,mod)
    if a.self_test:return
    n_null=a.n_null if a.n_null is not None else (100 if a.pilot else 1000)
    require(n_null>=2 and (a.pilot or n_null==1000),"Full run requires exactly 1000 null draws")
    require(1<=a.batch_pairs<=128,"Choose batch-pairs between 1 and 128")
    out=a.out or EXT/("06_external_ranking_pilot" if a.pilot else "06_external_ranking")
    require(not (out/"run_info.json").exists(),"Completed run exists; preserve or use a new --out")
    started=time.time();inputs={}
    def pin(path,digest):
        h=sha(path);require(h==digest,f"Frozen input hash mismatch: {path}");inputs[str(path)]=h
    pin(a.development/"run_info.json",DEV_SHA);dr=js(a.development/"run_info.json")
    require(dr["status"]=="PASS_DEVELOPMENT_ONLY" and dr["n_patients"]==43 and dr["n_profiles"]==130 and dr["n_candidates"]==10755 and dr["n_scored_mapped"]==884 and dr["n_null"]==1000 and dr["seed"]==SEED and dr["script_sha256"]==STEP09E_SHA,"Full 09e receipt required")
    require(dr["policy"]==step.POLICY and dr["max_historical_cosine_error"]<2e-6 and dr["max_direct_null_difference"]<1e-12,"09e policy or numerical checks differ")
    for name in ("features.npz","fixed_prior_scores.npz","profile_checks.csv","scoring_policy.json"):
        pin(a.development/name,dr["output_sha256"][name])
    require(js(a.development/"scoring_policy.json")==step.POLICY,"Frozen scoring policy differs")
    # Never read approval, external clinical or receptor labels during scoring.
    pin(a.harm/"run_info.json",HARM_SHA);hr=js(a.harm/"run_info.json")
    require(hr["status"]=="PASS_SIGNATURES_ONLY" and hr["n_development"]==43 and hr["n_external"]==303,"Full harmonization receipt required")
    for name in ("development_signatures.npz","external_signatures.npz","external_qc.tsv","harmonization_policy.json"):
        pin(a.harm/name,hr["output_sha256"][name])
    pin(a.consensus/"run_info.json",step.CACHE_SHA);cr=js(a.consensus/"run_info.json")
    pin(a.consensus/"compound_consensus.npz",cr["output_sha256"]["compound_consensus.npz"])
    pin(a.targets,step.TARGET_SHA);pin(a.ppi,step.PPI_SHA)
    for path,dig in [(a.step09e,STEP09E_SHA),(a.engine,step.ENGINE_SHA),(a.metrics,step.METRICS_SHA),(a.module_script,step.MODULE_SHA)]:pin(path,dig)
    for name in ("nodes.npy","allnodes.npy","degree.npy","meta.json","dist.npy"):
        dig=[v for k,v in dr["input_sha256"].items() if base(k)==name]
        require(len(dig)==1,f"Missing graph hash in 09e: {name}");pin(a.cache/name,dig[0])
    graph=js(a.cache/"meta.json")
    require(graph["ppi_sha256"]==step.PPI_SHA and graph["nodes"]==9823 and graph["diameter"]==14,"Graph metadata mismatch")
    nodes=np.load(a.cache/"nodes.npy",allow_pickle=False).astype(str)
    allnodes=set(np.load(a.cache/"allnodes.npy",allow_pickle=False).astype(str))
    degree=np.load(a.cache/"degree.npy",allow_pickle=False)
    require(len(nodes)==len(set(nodes))==len(degree)==9823 and len(allnodes)==10736 and set(nodes)<=allnodes and (degree>0).all(),"PPI axes mismatch")
    d=np.load(a.cache/"dist.npy",mmap_mode="r",allow_pickle=False)
    require(d.shape==(9823,9823) and d.dtype==np.uint16 and d.max()==14 and not d.diagonal().any(),"Distance cache invalid")
    matrix=np.asarray(d,dtype=np.uint8);del d
    look={g:i for i,g in enumerate(nodes)}
    with np.load(a.consensus/"compound_consensus.npz",allow_pickle=False) as z:
        D=z["consensus"].astype(float);dg=z["genes"].astype(str);names=z["drugs"].astype(str)
    require(D.shape==(10755,977) and len(set(dg))==977 and np.array_equal(names,np.unique(names)) and np.isfinite(D).all(),"Compound matrix mismatch")
    dn=np.linalg.norm(D,axis=1);require(np.all((np.abs(dn-1)<2e-6)|(dn==0)),"Consensus normalization invalid")
    t=pd.read_csv(a.targets,sep="\t",dtype=str,keep_default_na=False)
    t=t[t.drug.ne("")&t.target.ne("")]
    target=t.groupby("drug").target.agg(set).to_dict();B_all=[target.get(n,set())&allnodes for n in names]
    B=[np.asarray(sorted(look[g] for g in s if g in look),dtype=np.int64) for s in B_all]
    count=np.array([len(s) for s in B_all]);mapped=np.array([len(b)>0 for b in B]);require(mapped.sum()==884,"Drug target coverage changed")
    with np.load(a.harm/"development_signatures.npz",allow_pickle=False) as z:
        genes=z["genes"].astype(str);dev_ids=z["patient_ids"].astype(str);log=z["delta_log2"]
        land=z["is_lincs"];lcc=z["is_ppi_lcc"]
    require(len(genes)==len(set(genes))==13098 and len(dev_ids)==len(set(dev_ids))==43 and log.shape==(43,13098) and np.isfinite(log).all(),"Development axis mismatch")
    require(np.array_equal(land,np.isin(genes,dg)) and np.array_equal(lcc,np.isin(genes,nodes)) and int(land.sum())==957,"Frozen gene masks differ")
    pool=log.mean(axis=0);pool_m=mod.module(pool,genes)
    pool_A=np.asarray(sorted(look[g] for g in genes[pool_m!=0] if g in look),dtype=np.int64)
    require(len(pool_A)==180,"Frozen pool graph module differs")
    # Independently reproduce frozen pool reversal, Jaccard, raw distances and prior.
    with np.load(a.development/"features.npz",allow_pickle=False) as z:
        ids=z["profiles"].astype(str);ix=np.flatnonzero(ids=="FROZEN_DEV_POOL");require(len(ix)==1,"Frozen pool missing")
        j=ix[0];require(np.array_equal(z["drugs"],names) and np.array_equal(z["mapped"],mapped) and np.array_equal(z["target_count"],count),"Frozen candidate axes differ")
        pool_r=z["reversal"][j];pool_o=z["jaccard"][j];pool_p=z["prox_z"][j];pool_raw=z["prox_raw"][j]
    with np.load(a.development/"fixed_prior_scores.npz",allow_pickle=False) as z:
        ix=np.flatnonzero(z["profiles"]=="FROZEN_DEV_POOL")
        require(len(ix)==1 and np.array_equal(z["drugs"],names) and np.array_equal(z["mapped"],mapped) and np.array_equal(z["weights"],np.array(step.WEIGHTS)),"Frozen prior axes or weights differ")
        pool_prior=z["prior"][ix[0]]
    r0,n,z0=step.reversal(pool,genes,D,dg);o0,_=step.overlap(pool_m,genes,B_all)
    raw0=np.array([matrix[B[i]].min(axis=0)[pool_A].mean() for i in np.flatnonzero(mapped)])
    require(n==957 and z0==0 and np.array_equal(np.isfinite(pool_p),mapped) and np.array_equal(np.isfinite(pool_raw),mapped),"Frozen pool coverage differs")
    require(np.allclose(pool_r,r0,rtol=0,atol=2e-12) and np.array_equal(pool_o,o0) and np.allclose(pool_raw[mapped],raw0,rtol=0,atol=1e-12) and np.allclose(pool_prior,step.prior(pool_r,pool_p,pool_o),rtol=0,atol=2e-12),"Frozen pool numerical parity failed")
    print("Frozen 43-donor control: reversal, overlap, raw proximity and prior verified",flush=True)
    with np.load(a.harm/"external_signatures.npz",allow_pickle=False) as z:
        require(np.array_equal(z["genes"],genes) and np.array_equal(z["is_lincs"],land) and np.array_equal(z["is_ppi_lcc"],lcc),"External axis differs")
        ids=z["patient_ids"].astype(str);coh=z["cohorts"].astype(str);delta=z["delta_log2"];modules=z["module_log2"]
    require(len(ids)==303 and delta.shape==modules.shape==(303,13098) and not np.isinf(delta).any(),"External array shape or values invalid")
    require(dict(zip(*np.unique(coh,return_counts=True)))==EXPECTED and len(set(zip(coh,ids)))==303,"External cohort identity mismatch")
    qc=pd.read_csv(a.harm/"external_qc.tsv",sep="\t").set_index(["cohort","patient_id"])
    require(qc.index.is_unique and set(qc.index)==set(zip(coh,ids)),"External QC IDs differ")
    for i,(c,p) in enumerate(zip(coh,ids)):
        x=delta[i];m=modules[i];q=qc.loc[(c,p)]
        require(np.array_equal(m,mod.module(x,genes)) and (m!=0).sum()==300 and (np.isfinite(x)&land).sum()==q.n_original_lincs_landmarks and np.isfinite(x).sum()==q.n_original_genes and ((m!=0)&lcc).sum()==q.n_module_lcc,"09d profile mismatch: "+c+"/"+p)
        require((x[m==-1]<0).all() and (x[m==1]>0).all(),"Unexpected sign tail")
    print("All 303 external profiles match reviewed 09d coverage and module definitions.",flush=True)
    selected_pairs=sorted(range(len(ids)),key=lambda i:(coh[i],ids[i]))
    if a.pilot:selected_pairs=[next(i for i in selected_pairs if coh[i]==c) for c in sorted(EXPECTED)]
    selected=np.flatnonzero(mapped)
    if a.pilot:
        ordered=sorted(selected,key=lambda i:(len(B[i]),names[i]))
        selected=np.array([ordered[i] for i in np.linspace(0,len(ordered)-1,20,dtype=int)])
    groups=[selected_pairs[i:i+a.batch_pairs] for i in range(0,len(selected_pairs),a.batch_pairs)]
    config=dict(status="FROZEN_SCORING_CONFIG",policy=POLICY,development_policy=step.POLICY,seed=SEED,n_null=n_null,pilot=a.pilot,
                backend=a.backend,batch_pairs=a.batch_pairs,script_sha256=sha(Path(__file__)),inputs_sha256=inputs,
                selected_drugs=[names[i] for i in selected],batches=[[[str(coh[i]),str(ids[i])] for i in group] for group in groups],
                versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__))
    if a.backend=="gpu":
        import torch
        require(torch.cuda.is_available(),"CUDA unavailable")
        config["versions"]["torch"]=torch.__version__;config["gpu"]=torch.cuda.get_device_name(0)
    out.mkdir(parents=True,exist_ok=True);cfg=out/"scoring_config.json"
    if cfg.exists():require(js(cfg)==config,"Resume configuration differs: use original arguments or fresh --out")
    else:write_json(cfg,config)
    cfgsha=sha(cfg)
    frozen_file=out/"frozen_control.npz"
    frozen_info=out/"frozen_control.json"
    if frozen_info.exists():
        f=js(frozen_info);require(f["config_sha256"]==cfgsha and sha(frozen_file)==f["sha256"],"Frozen comparator checkpoint mismatch")
    else:
        # Recreate only an uncertified output of this exact configuration.
        save_npz(frozen_file,drugs=names,mapped=mapped,target_count=count,prior=pool_prior,
                 reversal=pool_r,jaccard=pool_o,prox_z=pool_p,prox_raw=pool_raw)
        write_json(frozen_info,dict(config_sha256=cfgsha,sha256=sha(frozen_file),scope="Frozen 09e development control; no clinical labels"))
    all_checks=[];manifest=[];max_direct=0.
    for b,group in enumerate(groups,1):
        dest=out/f"batch_{b:03d}.npz";receipt=out/f"batch_{b:03d}.json"
        keys=[f"{coh[i]}__{ids[i]}__{s}" for i in group for s in ("individual","coverage_matched_pool")]
        if receipt.exists():
            rec=js(receipt)
            require(rec["status"]=="PASS_BATCH" and rec["config_sha256"]==cfgsha and rec["profiles"]==keys and sha(dest)==rec["sha256"],"Batch checkpoint mismatch")
            with np.load(dest,allow_pickle=False) as z:
                require(np.array_equal(z["profiles"],keys) and np.array_equal(z["drugs"],names) and z["reversal"].shape==(len(keys),len(names)),"Batch resume axes mismatch")
            print(f"Reused batch {b}/{len(groups)} ({len(group)} pairs)",flush=True)
        else:
            print(f"Batch {b}/{len(groups)} ({len(group)} pairs, {len(keys)} profiles)",flush=True)
            R=[];O=[];I=[];A=[];checks=[];mcache={}
            for i in group:
                x=delta[i]
                for sc in ("individual","coverage_matched_pool"):
                    key=f"{coh[i]}__{ids[i]}__{sc}"
                    if sc=="individual":v=x;m=modules[i]
                    else:v=mask_pool(pool,x);m=mod.module(v,genes)
                    obs=np.isfinite(v);require(np.array_equal(obs,np.isfinite(x)),"Coverage mismatch")
                    if sc=="coverage_matched_pool":
                        maskkey=hashlib.sha256(np.packbits(obs).tobytes()).hexdigest()
                    else:maskkey=None
                    if maskkey is not None and maskkey in mcache:r,o,inter,n,zero,A0=mcache[maskkey]
                    else:
                        r,n,zero=step.reversal(v,genes,D,dg);o,inter=step.overlap(m,genes,B_all)
                        A0=np.asarray(sorted(look[g] for g in genes[m!=0] if g in look),dtype=np.int64)
                        if maskkey is not None:mcache[maskkey]=(r,o,inter,n,zero,A0)
                    require(len(A0)>0 and n==int((obs&land).sum()) and (m!=0).sum()==300,"Profile coverage invalid")
                    R.append(r);O.append(o);I.append(inter);A.append(A0)
                    checks.append(dict(profile=key,cohort=str(coh[i]),patient_id=str(ids[i]),scope=sc,n_measured_original=int(obs.sum()),n_common_lincs=n,
                                       n_zero_drug_norm=zero,module_lcc=len(A0),n_module=300,n_nonzero_overlap=int((inter>0).sum()),
                                       n_source_patients=1 if sc=="individual" else 43))
            R=np.asarray(R);O=np.asarray(O);I=np.asarray(I)
            r_raw,p_z,mu,sd,audit=step.proximity(e,matrix,A,B,degree,selected,n_null,a.backend,a.pilot)
            P=np.full_like(R,np.nan);Raw=P.copy();P[:,selected]=p_z;Raw[:,selected]=r_raw
            data=dict(profiles=np.asarray(keys,dtype=str),cohorts=np.asarray([coh[i] for i in group for _ in range(2)],dtype=str),
                      patient_ids=np.asarray([ids[i] for i in group for _ in range(2)],dtype=str),
                      scopes=np.tile(np.asarray(["individual","coverage_matched_pool"]),len(group)),drugs=names,
                      reversal=R,jaccard=O,overlap_count=I,prox_z=P,prox_raw=Raw,
                      null_drug_indices=selected,null_mean=mu,null_sd=sd,mapped=mapped,target_count=count)
            if not a.pilot:
                require(np.array_equal(np.isfinite(P),np.broadcast_to(mapped,P.shape)),"Mapped coverage mismatch")
                S=np.stack([step.prior(r,p,o) for r,p,o in zip(R,P,O)])
                require(np.isfinite(S).all(),"Nonfinite integrated score");data["prior"]=S
            save_npz(dest,**data)
            rec=dict(status="PASS_BATCH",config_sha256=cfgsha,profiles=keys,n_pairs=len(group),n_profiles=len(keys),**audit,sha256=sha(dest),profile_checks=checks)
            write_json(receipt,rec)
            del R,O,I,A,P,Raw,data,mcache
            gc.collect()
            if a.backend=="gpu":
                import torch
                torch.cuda.empty_cache()
            print(f"Batch {b}/{len(groups)} saved and validated",flush=True)
        all_checks.extend(rec["profile_checks"]);max_direct=max(max_direct,rec["max_direct_null_difference"])
        manifest.append(dict(batch=b,file=dest.name,receipt=receipt.name,n_pairs=rec["n_pairs"],n_profiles=rec["n_profiles"],sha256=rec["sha256"],receipt_sha256=sha(receipt)))
    df=pd.DataFrame(all_checks)
    require(len(df)==2*len(selected_pairs) and df.profile.is_unique and sum(m["n_pairs"] for m in manifest)==len(selected_pairs),"Incomplete external score batches")
    df.to_csv(out/"profile_checks.csv",index=False)
    pd.DataFrame(manifest).to_csv(out/"batch_manifest.csv",index=False)
    write_json(out/"scoring_policy.json",{"external":POLICY,"frozen_09e":step.POLICY})
    info=dict(status="PASS_EXTERNAL_PILOT_NO_RANKING" if a.pilot else "PASS_EXTERNAL_SCORE_ONLY",
              scope="Score generation without external clinical, receptor or reference labels; no metrics",
              n_patients=len(selected_pairs),n_profiles=len(df),cohort_counts={str(k):int(v) for k,v in df[df.scope=="individual"].groupby("cohort").size().items()},
              n_candidates=len(names),n_scored_mapped=len(selected),n_null=n_null,seed=SEED,n_batches=len(groups),
              max_direct_null_difference=max_direct,development_receipt_sha256=DEV_SHA,harmonization_receipt_sha256=HARM_SHA,
              script_sha256=sha(Path(__file__)),config_sha256=cfgsha,policy=POLICY,elapsed_seconds=time.time()-started,
              output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and not p.name.endswith(".tmp")},command=sys.argv,versions=config["versions"])
    write_json(out/"run_info.json",info)
    print(json.dumps({k:v for k,v in info.items() if k!="output_sha256"},indent=2),flush=True)
    print("CHECKS PASSED — "+("pilot scores only; no integrated ranking" if a.pilot else "external scores frozen, no outcome metrics"))
if __name__=="__main__":main()
