"""JBHI revision 09e: development-only, fixed-prior scale/coverage comparison.
Never opens external_signatures.npz or external clinical labels. Reuses
verified MCF7 consensus, PPI distance cache and 07d degree-matched null engine.
No supervised refit/tuning, no change to the historical branch.
"""
import argparse, hashlib, importlib.util, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
import scipy, sklearn

ROOT=Path("major_revision")
HARM=ROOT/"09_external/04_harmonized_signatures"
HARM_SHA="b97bda362fd02e8aff249f43c43cb7904a0425bc9a62bd506e69ba0d07d284e3"
CACHE_SHA="0b53a64b38c5369ee1e7234b31aff63a6bdc75616b2a37245e231be92aa2571a"
RANK_SHA="a0e3debaf001d22aa969eeddee3c2587d4792299985b73e17b95e142a2e8d3bf"
PROX_CONFIG_SHA="1509dd2c604e80b6472973a8613c2006c817f0644864ef9d028cd7cd1e3578e9"
PROX_RUN_SHA="e4bbde44e9133db1a96a3e08447951133432c523d8e646ff8dfe625a4bda749b"
ENGINE_SHA="34ab63014641cf79d7d5dbcc280bb745f0bb0bcc66230b60f2b841c072210cde"
METRICS_SHA="8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239"
MODULE_SHA="d272ff5332d4c6ee3ed94756a1a05335948d0c0d425623feb1dfa6cd6008a88b"
PPI_SHA="4019e89bef48b008125e7a3d40184bda22269075e154d430cd0fc8196bee7b93"
TARGET_SHA="37f961cb484d6a0a79700da2cafa3b68800a7ecd8967090427bc829f4cebf64c"
SEED=20261225
WEIGHTS=(.6,.2,.2)
METHODS=("log_individual_prior","linear_individual_prior","log_cohort_prior","historical_07e_prior",
         "log_reversal_only","log_proximity_only","log_overlap_only","log_no_proximity","target_count","target_availability")
CONTRASTS=("linear_individual_prior","log_cohort_prior","historical_07e_prior","log_reversal_only",
           "log_proximity_only","log_overlap_only","log_no_proximity","target_count","target_availability")
POLICY={
    "primary":"Fixed .60/.20/.20 prior, no EN, no learned weights. Log branch defined by 09d, not selected by AUROC.",
    "reversal":"Negative cosine. Renormalize both disease and drug vectors on exactly the same finite observed original-LINCS intersection. If a drug has zero norm on that intersection assign neutral reversal 0 and count it. Zero disease query is a failure.",
    "graph":"Original frozen LCC distances. Mean over module nodes of min distance to drug target nodes. 1000 degree-matched node-set draws with 07d histogram-specific seed 20261225; no graph rewiring. Missing proximity (no LCC targets) is neutral after full-universe z scaling.",
    "overlap":"Historical Jaccard: observed 300-gene module versus drug targets in all original graph nodes (including non-LCC component targets).",
    "normalization":"Per-profile population z scores over 10755 candidates; proximity z standardized only among mapped candidates, then missing mapped feature set to 0. Full-universe ranking scores also used for mapped-only evaluation.",
    "controls":"Matched linear individual (same biological reference axis and observed cosine), 42-donor mean log contrast (test excluded), archived 07e individual prior, isolated evidence, no proximity, target count and mapped availability. Full 43-donor log profile scored but not evaluated in development; frozen comparator for external test.",
    "endpoints":"Frozen reference labels from 07e; full 10755 candidates, mapped 884 candidates, 10-drug expression-receptor proxy compatibility (28 patients have both classes). Labels measure reference agreement, not response.",
    "comparative_tests":"Exploratory paired Wilcoxon AUROC differences, Holm across the 27 predeclared comparisons; shared labels and overlapping LOPO donor sets limit independence.",
    "freeze":"Do not tune this policy based on development or external results. No external signatures/labels opened, no external scores. If a technical failure occurs, correct and document it without external outcomes."
}
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def js(p): return json.loads(p.read_text(encoding="utf-8"))
def base(k): return str(k).replace(chr(92),"/").split("/")[-1]
def paths(d):return {str(k).replace(chr(92),"/"):v for k,v in d.items()}
def load_module(path,digest,name):
    require(sha(path)==digest,f"Script hash mismatch: {path}")
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def zscore(x):
    x=np.asarray(x,dtype=float);out=np.zeros_like(x);ok=np.isfinite(x)
    if ok.any():
        mu=x[ok].mean();sd=x[ok].std(ddof=0)
        if sd>0:out[ok]=(x[ok]-mu)/sd
    return out
def prior(r,p,o):return .6*zscore(r)+.2*zscore(-np.asarray(p,dtype=float))+.2*zscore(o)
def reversal(delta,axis,drug,drug_genes):
    # All inputs exact symbols; retain the drug reference's own axis order.
    index=pd.Index(axis).get_indexer(drug_genes);j=np.flatnonzero(index>=0)
    j=j[np.isfinite(delta[index[j]])]
    require(len(j)>0,"No measured common genes")
    q=delta[index[j]];norm=np.linalg.norm(q)
    require(norm>0 and np.isfinite(norm),"Zero disease query")
    D=drug[:,j];dn=np.linalg.norm(D,axis=1)
    out=np.zeros(len(D));nz=dn>0
    out[nz]=-(D[nz]@(q/norm))/dn[nz]
    require(np.isfinite(out).all() and np.max(np.abs(out))<=1+1e-10,"Cosine invalid")
    return np.clip(out,-1,1),len(j),int((~nz).sum())
def overlap(m,axis,target_sets):
    module=set(axis[m!=0])
    inter=np.array([len(module & b) for b in target_sets],dtype=int)
    counts=np.array([len(b) for b in target_sets],dtype=int)
    return inter/(len(module)+counts-inter),inter
def proximity(engine,matrix,A,B,degree,selected,n_null,backend,pilot):
    # A = lists of LCC indices per profile; B = lists per candidate.
    bounds=np.unique(np.quantile(degree,np.linspace(0,1,11)))
    mem=np.searchsorted(bounds[1:-1],degree,side="right")
    bins=[np.flatnonzero(mem==i) for i in range(int(mem.max())+1)]
    require(all(len(b)>0 for b in bins),"Empty degree bin")
    hA=[engine.hist(x,mem,len(bins)) for x in A];hB=[engine.hist(B[i],mem,len(bins)) for i in selected]
    ah=sorted(set(hA));bh=sorted(set(hB))
    ai={h:i for i,h in enumerate(ah)};bi={h:i for i,h in enumerate(bh)}
    ia=np.array([ai[h] for h in hA]);ib=np.array([bi[h] for h in hB])
    start=time.time()
    obs=np.empty((len(A),len(selected)))
    # target to each module node, then average module minimum distance
    for j,i in enumerate(selected):
        near=matrix[B[i]].min(axis=0)
        obs[:,j]=[near[x].mean() for x in A]
    draws=[engine.sample_sets(h,bins,n_null,SEED,"module") for h in ah]
    eng=engine.Engine(matrix,backend,draws)
    mu=np.empty((len(ah),len(bh)));sd=mu.copy();maxerr=0.
    print(f"{len(A)} profiles, {len(selected)} mapped drugs, {len(ah)} unique module histograms, {len(bh)} target histograms",flush=True)
    for j,h in enumerate(bh):
        bb=engine.sample_sets(h,bins,n_null,SEED,"target")
        u,s,vals=eng.moments(bb)
        require(np.isfinite(u).all() and np.isfinite(s).all() and (s>0).all(),"Invalid null moments")
        if j in (0,len(bh)-1) or pilot:
            for i in (range(len(ah)) if pilot else sorted({0,len(ah)-1})):
                direct=engine.direct(matrix,draws[i],bb)
                e=float(np.max(np.abs(direct-vals[i])))
                require(e<1e-12 and abs(direct.mean()-u[i])<1e-12 and abs(direct.std()-s[i])<1e-12,"Direct/optimized null mismatch")
                maxerr=max(maxerr,e)
        mu[:,j]=u;sd[:,j]=s
        if (j+1)%25==0 or j+1==len(bh):print(f"Null groups {j+1}/{len(bh)}; {time.time()-start:.1f}s",flush=True)
    mean=mu[ia[:,None],ib[None,:]];std=sd[ia[:,None],ib[None,:]]
    values=(obs-mean)/std
    require(np.isfinite(values).all(),"Nonfinite proximity")
    return obs,values,mean,std,dict(n_module_histograms=len(ah),n_target_histograms=len(bh),max_direct_null_difference=maxerr)
def self_test(engine,metrics,mod):
    engine.self_test();metrics.self_test();mod.self_test()
    genes=np.array(["A","B","C","D"]);drug=np.array([[1.,-1.,2.,4.],[0.,0.,1.,0.]])
    r,n,zero=reversal(np.array([-1.,1.,np.nan,np.nan]),genes,drug,genes)
    require(n==2 and zero==1 and np.allclose(r,[1,0]),"Restricted cosine polarity/missing test failed")
    o,inter=overlap(np.array([-1,1,0,0]),genes,[{"A","C"},set()])
    require(np.allclose(o,[1/3,0]) and np.array_equal(inter,[1,0]),"Jaccard test failed")
    require(np.array_equal(zscore([np.nan,1.,3.]),[0.,-1.,1.]),"Z missing convention failed")
    require(np.allclose(prior([1.,2.],[np.nan,-2.],[0.,1.]),[-.8,.8]),"Prior formula failed")
    # Independent mini-graph tests the new wrapper, not just prior 07d code.
    m=np.abs(np.arange(9)[:,None]-np.arange(9)[None,:]).astype(np.uint8)
    a=[np.array([0,2,5]),np.array([1,4,8])]
    b=[np.array([3]),np.array([0,8])]
    raw,zz,mu,sd,audit=proximity(engine,m,a,b,np.ones(9),np.array([0,1]),73,"cpu",True)
    check=np.array([[m[np.ix_(x,y)].min(axis=1).mean() for y in b] for x in a])
    require(np.allclose(raw,check) and np.allclose(zz,(raw-mu)/sd) and audit["max_direct_null_difference"]<1e-12,"Wrapper parity failed")
    print("SELF-TEST PASS — observed-gene cosine, zero drug norm, historical Jaccard, neutral missing proximity, fixed prior and proximity wrapper")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--harm",type=Path,default=HARM)
    ap.add_argument("--consensus",type=Path,default=ROOT/"08_cache/lincs_consensus_unicode")
    ap.add_argument("--cache",type=Path,default=ROOT/"08_cache/ppi_lcc")
    ap.add_argument("--targets",type=Path,default=Path("data/drug_targets.tsv"))
    ap.add_argument("--ppi",type=Path,default=Path("data/ppi_edges.tsv"))
    ap.add_argument("--prox",type=Path,default=ROOT/"02_experiments/pooled_proximity_full")
    ap.add_argument("--ranking",type=Path,default=ROOT/"03_results/pooled_ranking_evaluation")
    ap.add_argument("--engine",type=Path,default=Path(__file__).with_name("07d_pooled_proximity.py"))
    ap.add_argument("--metrics",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    ap.add_argument("--module-script",type=Path,default=Path(__file__).with_name("09d_prepare_harmonized_signatures_v2.py"))
    ap.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    ap.add_argument("--n-null",type=int)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--out",type=Path)
    a=ap.parse_args()
    e=load_module(a.engine,ENGINE_SHA,"step07d");met=load_module(a.metrics,METRICS_SHA,"step07e");mod=load_module(a.module_script,MODULE_SHA,"step09d")
    self_test(e,met,mod)
    if a.self_test:return
    n_null=a.n_null if a.n_null is not None else (100 if a.pilot else 1000)
    require(n_null>=2 and (a.pilot or n_null==1000),"Full comparison requires 1000 null draws")
    out=a.out or ROOT/"09_external"/("05_development_pilot" if a.pilot else "05_development_evaluation")
    require(not out.exists() or not any(out.iterdir()),"Output folder not empty; use fresh --out")
    start=time.time();inputs={}
    def pin(p,h=None):
        v=sha(p);require(h is None or v==h,f"Provenance mismatch: {p}");inputs[str(p)]=v;return v
    for p,h in [(a.harm/"run_info.json",HARM_SHA),(a.consensus/"run_info.json",CACHE_SHA),
                (a.ranking/"run_info.json",RANK_SHA),(a.prox/"run_info.json",PROX_RUN_SHA),
                (a.prox/"checkpoint_config.json",PROX_CONFIG_SHA),(a.targets,TARGET_SHA),(a.ppi,PPI_SHA),
                (a.engine,ENGINE_SHA),(a.metrics,METRICS_SHA),(a.module_script,MODULE_SHA)]:
        pin(p,h)
    hr=js(a.harm/"run_info.json");cr=js(a.consensus/"run_info.json");rr=js(a.ranking/"run_info.json")
    pr=js(a.prox/"run_info.json");pc=js(a.prox/"checkpoint_config.json")
    require(hr["status"]=="PASS_SIGNATURES_ONLY" and hr["n_development"]==43 and hr["n_external"]==303,"Missing 09d full result")
    require(cr["status"]=="PASS" and cr["n_patients_verified"]==43 and cr["n_drugs"]==10755 and cr["n_genes"]==977 and cr["max_cosine_error"]<2e-6,"Consensus audit invalid")
    require(rr["status"]=="PASS" and rr["n_patients"]==43 and rr["n_compat_evaluable"]==28,"07e full result required")
    require(pr["status"]=="PASS" and pr["n_profiles"]==129 and pr["n_null"]==1000 and pc["seed"]==SEED and not pc["pilot"],"07d provenance invalid")
    # Explicitly do not open or verify the external expression/clinical data.
    for n in ("development_signatures.npz","development_qc.tsv","harmonization_policy.json"):pin(a.harm/n,hr["output_sha256"][n])
    pin(a.consensus/"compound_consensus.npz",cr["output_sha256"]["compound_consensus.npz"])
    pin(a.prox/"profile_checks.csv",pr["output_sha256"]["profile_checks.csv"])
    rank_outputs=paths(rr["output_sha256"]);rank_inputs=paths(rr["input_sha256"])
    pin(a.ranking/"per_patient.csv",rank_outputs["per_patient.csv"])
    prev=pd.read_csv(a.ranking/"per_patient.csv")
    prev=prev[(prev.profile_scope=="individual")&(prev.method=="prior")].set_index(["patient","endpoint"])
    # Graph cache pinned to the already audited 07d run (including distance bytes).
    for n in ("nodes.npy","allnodes.npy","degree.npy","meta.json","dist.npy"):
        matches=[v for k,v in pc["inputs_sha256"].items() if base(k)==n]
        require(len(matches)==1,f"Missing graph pin: {n}");pin(a.cache/n,matches[0])
    meta=js(a.cache/"meta.json")
    require(meta["ppi_sha256"]==PPI_SHA and meta["nodes"]==9823 and meta["diameter"]==14,"Graph metadata mismatch")
    nodes=np.load(a.cache/"nodes.npy",allow_pickle=False).astype(str);allnodes=set(np.load(a.cache/"allnodes.npy",allow_pickle=False).astype(str))
    degree=np.load(a.cache/"degree.npy",allow_pickle=False)
    require(len(nodes)==len(set(nodes))==len(degree)==9823 and len(allnodes)==10736 and set(nodes)<=allnodes and (degree>0).all(),"Graph axes mismatch")
    dist=np.load(a.cache/"dist.npy",mmap_mode="r",allow_pickle=False)
    require(dist.shape==(9823,9823) and dist.dtype==np.uint16 and dist.max()==14 and not dist.diagonal().any(),"Invalid distance matrix")
    matrix=np.asarray(dist,dtype=np.uint8);del dist
    with np.load(a.consensus/"compound_consensus.npz",allow_pickle=False) as f:
        D=f["consensus"].astype(float);dgenes=f["genes"].astype(str);names=f["drugs"].astype(str)
    require(D.shape==(10755,977) and np.isfinite(D).all() and np.array_equal(names,np.unique(names)) and len(set(dgenes))==977,"Drug cache axes mismatch")
    dnorm=np.linalg.norm(D,axis=1)
    require(np.all((np.abs(dnorm-1)<2e-6)|(dnorm==0)),"Drug consensus not unit length or zero")
    with np.load(a.harm/"development_signatures.npz",allow_pickle=False) as f:
        genes=f["genes"].astype(str);ids=f["patient_ids"].astype(str)
        log=f["delta_log2"];linear=f["delta_linear"];logmod=f["module_log2"];linmod=f["module_linear"]
        land=f["is_lincs"];lcc=f["is_ppi_lcc"]
    require(len(genes)==13098 and len(set(genes))==13098 and len(ids)==43 and len(set(ids))==43 and all(x.shape==(43,13098) for x in (log,linear,logmod,linmod)),"Development arrays mismatch")
    require(np.isfinite(log).all() and np.isfinite(linear).all() and np.array_equal(land,np.isin(genes,dgenes)) and np.array_equal(lcc,np.isin(genes,nodes)) and int(land.sum())==957,"Development gene mask mismatch")
    require(all(np.array_equal(mod.module(v,genes),m) for v,m in zip(log,logmod)) and all(np.array_equal(mod.module(v,genes),m) for v,m in zip(linear,linmod)),"09d module reconstruction mismatch")
    qc=pd.read_csv(a.harm/"development_qc.tsv",sep="\t").set_index("patient_id")
    require(set(qc.index)==set(ids) and np.array_equal(qc.loc[ids,"n_module_lcc"].to_numpy(),np.sum((logmod!=0)&lcc,axis=1)),"Development QC/count mismatch")
    t=pd.read_csv(a.targets,sep="\t",dtype=str,keep_default_na=False)
    t=t[t.drug.ne("")&t.target.ne("")]
    targets=t.groupby("drug").target.agg(set).to_dict();B_all=[targets.get(n,set())&allnodes for n in names]
    count=np.array([len(s) for s in B_all]);look={g:i for i,g in enumerate(nodes)}
    B=[np.array(sorted(look[g] for g in s if g in look),dtype=np.int64) for s in B_all]
    mapped=np.array([len(b)>0 for b in B]);require(mapped.sum()==884,"Mapped drug universe changed")
    # Old raw cosine reconstructed on historical 977-axis padded query and checked for all 43.
    j=pd.Index(genes).get_indexer(dgenes);ok=j>=0
    old=np.zeros((43,len(dgenes)));old[:,ok]=linear[:,j[ok]]
    old=old/np.linalg.norm(old,axis=1,keepdims=True)
    archived_cos=-(old@D.T);maxparity=0.
    checks=pd.read_csv(a.prox/"profile_checks.csv").set_index("profile")
    for i,pid in enumerate(ids):
        key=pid+"__individual";f=a.prox/f"features_{key}.parquet"
        pin(f,str(checks.loc[key,"feature_sha256"]))
        # Cross-check same table also against 07e verified input hash.
        matches=[v for k,v in rank_inputs.items() if base(k)==f.name]
        require(len(matches)==1 and matches[0]==inputs[str(f)],f"07e feature hash mismatch: {pid}")
        ar=pd.read_parquet(f).sort_values("drug")
        require(np.array_equal(ar.drug.to_numpy(),names) and np.array_equal(ar.prox_z.notna().to_numpy(),mapped) and np.array_equal(ar.n_targets_hit.to_numpy(),count),"Archived candidate/target parity failed")
        err=float(np.max(np.abs(archived_cos[i]-ar.reversal_score.to_numpy(float))))
        require(err<2e-6,f"Historical cosine parity failed {pid}: {err}");maxparity=max(maxparity,err)
    print(f"All 43 historical reversal vectors verified; max error {maxparity:.3g}",flush=True)
    use=np.arange(min(3,len(ids))) if a.pilot else np.arange(len(ids))
    keys=[];deltas=[];modules=[];donors=[];scope=[]
    def add(key,d,m,don,sc):
        keys.append(key);deltas.append(d);modules.append(m);donors.append(";".join(don));scope.append(sc)
    for i in use:
        pid=ids[i];ix=np.arange(len(ids))!=i;pooled=log[ix].mean(axis=0)
        add(pid+"__linear_individual",linear[i],linmod[i],[pid],"linear_individual")
        add(pid+"__log_individual",log[i],logmod[i],[pid],"log_individual")
        add(pid+"__log_cohort",pooled,mod.module(pooled,genes),ids[ix],"log_cohort")
    pool=log.mean(axis=0)
    add("FROZEN_DEV_POOL",pool,mod.module(pool,genes),ids,"fixed_external_control")
    A=[np.array(sorted(look[g] for g in genes[m!=0] if g in look),dtype=np.int64) for m in modules]
    require(all(len(x)>0 for x in A),"Empty LCC module")
    R=[];O=[];I=[];coverage=[]
    for key,d,m,ns,sc,x in zip(keys,deltas,modules,donors,scope,A):
        r,n,zero=reversal(d,genes,D,dgenes);o,inter=overlap(m,genes,B_all)
        R.append(r);O.append(o);I.append(inter)
        coverage.append(dict(profile=key,scope=sc,n_source_patients=len(ns.split(";")),source_patients=ns,n_common_lincs=n,n_zero_drug_norm=zero,module_lcc=len(x),n_module=int((m!=0).sum()),n_nonzero_overlap=int((inter>0).sum())))
    R=np.asarray(R);O=np.asarray(O);I=np.asarray(I)
    chosen=np.flatnonzero(mapped)
    if a.pilot:
        ordered=sorted(chosen,key=lambda i:(len(B[i]),names[i]))
        chosen=np.array([ordered[i] for i in np.linspace(0,len(ordered)-1,20,dtype=int)])
    P_raw,P_z,mu,sd,qa=proximity(e,matrix,A,B,degree,chosen,n_null,a.backend,a.pilot)
    P=np.full_like(R,np.nan);raw=P.copy();P[:,chosen]=P_z;raw[:,chosen]=P_raw
    # Pilot only uses 20 mapped proximity scores; it must never publish rankings.
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(coverage).to_csv(out/"profile_checks.csv",index=False)
    (out/"scoring_policy.json").write_text(json.dumps(POLICY,indent=2)+"\n",encoding="utf-8")
    np.savez_compressed(out/"features.npz",profiles=np.asarray(keys,dtype=str),scopes=np.asarray(scope,dtype=str),drugs=names,
                reversal=R,jaccard=O,overlap_count=I,prox_z=P,prox_raw=raw,mapped=mapped,target_count=count,
                null_drug_indices=chosen,null_mean=mu,null_sd=sd)
    if not a.pilot:
        require(np.array_equal(np.isfinite(P),np.broadcast_to(mapped,P.shape)),"Full proximity coverage mismatch")
        S=np.stack([prior(r,p,o) for r,p,o in zip(R,P,O)])
        np.savez_compressed(out/"fixed_prior_scores.npz",profiles=np.asarray(keys,dtype=str),drugs=names,prior=S,
                            mapped=mapped,weights=np.asarray(WEIGHTS))
        loc={k:i for i,k in enumerate(keys)};rows=[];sim=[];refs=None;cs=None
        # Metrics only use the development labels already frozen in the 07e predictions.
        for pid in ids:
            pred={}
            for mode in ("shared","compat"):
                file=f"predictions/{mode}_{pid}.parquet";path=a.ranking/file
                pin(path,rank_outputs[file]);pred[mode]=pd.read_parquet(path).sort_values("drug").reset_index(drop=True)
            sh=pred["shared"];co=pred["compat"]
            require(np.array_equal(sh.drug.to_numpy(),names) and np.array_equal(sh.ppi_mapped.to_numpy(),mapped),"Frozen shared axis mismatch")
            y=sh.label.to_numpy(int)
            require(y.sum()==17 and y[mapped].sum()==16 and set(np.unique(y))=={0,1},"Frozen shared labels mismatch")
            ref=set(names[y==1]);refs=ref if refs is None else refs;require(ref==refs,"Reference set varies across patients")
            ix=pd.Index(names).get_indexer(co.drug);require(len(co)==10 and co.drug.is_unique and (ix>=0).all() and set(co.label)<={0,1},"Frozen compatibility labels invalid")
            cs=set(co.drug) if cs is None else cs;require(set(co.drug)==cs,"Compatibility candidate set varies")
            require(np.allclose(sh.individual_prior.to_numpy()[ix],co.individual_prior.to_numpy(),rtol=0,atol=1e-12),"Archived prior differs by endpoint")
            li=loc[pid+"__log_individual"];lin=loc[pid+"__linear_individual"];pool_i=loc[pid+"__log_cohort"]
            sc={"log_individual_prior":S[li],"linear_individual_prior":S[lin],"log_cohort_prior":S[pool_i],
                "historical_07e_prior":sh.individual_prior.to_numpy(float),"log_reversal_only":R[li],
                "log_proximity_only":zscore(-P[li]),"log_overlap_only":O[li],
                "log_no_proximity":.75*zscore(R[li])+.25*zscore(O[li]),"target_count":count.astype(float),"target_availability":mapped.astype(float)}
            for end,y0,ii,top in (("shared_all",y,np.arange(len(names)),True),("shared_mapped",y[mapped],np.flatnonzero(mapped),True),("compat",co.label.to_numpy(int),ix,False)):
                for method,scores in sc.items():
                    row=dict(patient=pid,endpoint=end,method=method,**met.metrics(y0,scores[ii],names[ii],top))
                    if method=="historical_07e_prior":
                        oldrow=prev.loc[(pid,end)]
                        for field in ("auc","ap","hit25","tie_expected_hit25") if top else ("auc","ap"):
                            require(np.isclose(row[field],oldrow[field],rtol=0,atol=1e-12,equal_nan=True),f"Archived metric parity failure: {pid}/{end}/{field}")
                    rows.append(row)
            for m in ("linear_individual_prior","log_cohort_prior","historical_07e_prior"):
                for endpoint,ii in (("shared_all",np.arange(len(names))),("shared_mapped",np.flatnonzero(mapped))):
                    x=sc["log_individual_prior"][ii];y0=sc[m][ii];nm=names[ii]
                    t1=set(nm[np.lexsort((nm,-x))[:25]]);t2=set(nm[np.lexsort((nm,-y0))[:25]])
                    sim.append(dict(patient=pid,endpoint=endpoint,control=m,spearman=float(spearmanr(x,y0).statistic),top25_overlap=len(t1&t2)))
        df=pd.DataFrame(rows);require(len(df)==43*3*len(METHODS),"Metric rows incomplete")
        require(df[(df.endpoint=="compat")&(df.method=="log_individual_prior")].auc.count()==28,"Unexpected evaluable compatibility patients")
        summary=df.groupby(["endpoint","method"],sort=True).agg(n_evaluable=("auc","count"),median_auc=("auc","median"),mean_auc=("auc","mean"),mean_ap=("ap","mean"),hit10=("hit10","mean"),hit25=("hit25","mean"),hit50=("hit50","mean"),tie_expected_hit25=("tie_expected_hit25","mean")).reset_index()
        comp=[]
        for endpoint,g in df.groupby("endpoint"):
            pivot=g.pivot(index="patient",columns="method",values="auc")
            for control in CONTRASTS:
                dd=(pivot["log_individual_prior"]-pivot[control]).dropna().to_numpy(float)
                comp.append(dict(endpoint=endpoint,control=control,n_evaluable=len(dd),mean_delta_auc=float(dd.mean()),median_delta_auc=float(np.median(dd)),
                    wins=int((dd>1e-12).sum()),losses=int((dd< -1e-12).sum()),ties=int((np.abs(dd)<=1e-12).sum()),
                    nominal_p=float(wilcoxon(dd).pvalue) if len(dd) and (dd!=0).any() else 1.))
        comp=pd.DataFrame(comp);comp["holm_p_exploratory"]=met.holm(comp.nominal_p)
        for n,table in [("per_patient.csv",df),("summary.csv",summary),("paired_comparisons.csv",comp),("ranking_similarity.csv",pd.DataFrame(sim))]:
            table.to_csv(out/n,index=False)
        (out/"frozen_reference_drugs.json").write_text(json.dumps({"shared":sorted(refs),"compatibility_drugs":sorted(cs)},indent=2)+"\n")
        print(summary.to_string(index=False),flush=True)
    info=dict(status="PASS_PILOT_NO_RANKING" if a.pilot else "PASS_DEVELOPMENT_ONLY",scope="Development only; no external expression or clinical data used",
              n_patients=len(use),n_profiles=len(keys),n_candidates=len(names),n_scored_mapped=len(chosen),n_null=n_null,seed=SEED,
              max_historical_cosine_error=maxparity,**qa,policy=POLICY,backend=a.backend,
              elapsed_seconds=time.time()-start,script_sha256=sha(Path(__file__)),input_sha256=inputs,
              output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},
              command=sys.argv,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (out/"run_info.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in info.items() if k!="input_sha256"},indent=2),flush=True)
    print("CHECKS PASSED — "+("pilot only; no performance" if a.pilot else "development validation complete; external still unevaluated"))
if __name__=="__main__":main()
