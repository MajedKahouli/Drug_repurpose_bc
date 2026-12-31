"""JBHI-03838-2026 — Step 08a: matched network-method benchmarks.

Published equations adapted to the frozen patient modules, STRING graph and
DGIdb mapping: Guney et al. (2016), Fiscon et al. (2021, SAveRUNNER), and the
drug-target-seeded RWR enrichment screening component of CHANCE (2025).
Not a reproduction of the original datasets, NetMedPy package, or full CHANCE.
No response labels or approval labels used to construct the baselines.
"""
import argparse, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import coo_matrix, diags
from scipy.special import expit
from scipy.stats import hypergeom, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path("major_revision")
D_SHA="34ab63014641cf79d7d5dbcc280bb745f0bb0bcc66230b60f2b841c072210cde"
E_SHA="8c703509345512bdaa32fc98f7aba52543fe918dbd653831c61c9b12005d8239"
D_CONFIG="1509dd2c604e80b6472973a8613c2006c817f0644864ef9d028cd7cd1e3578e9"
E_RUN_SHA="a0e3debaf001d22aa969eeddee3c2587d4792299985b73e17b95e142a2e8d3bf"
SEED=20261225
RESTART=.7
TOP_FRAC=.044
Z_CUT=-1.65

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def read_json(p): return json.loads(p.read_text(encoding="utf-8"))

def normpath(p): return str(p).replace("\\","/")

def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def replace_retry(tmp,dest):
    for k in range(9):
        try: os.replace(tmp,dest);return
        except PermissionError:
            if k==8: raise
            time.sleep(min(2,.15*2**k))

def save_json(p,x):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2),encoding="utf-8");replace_retry(tmp,p)

def save_npz(p,**x):
    tmp=p.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f,**x)
    replace_retry(tmp,p)

def greedy_clusters(weights):
    """Weighted undirected greedy modularity maximization (positive gains).
    Deterministic lexicographic merge order for equal gains; singleton vertices
    with no links are outside the association graph.
    """
    n=len(weights); require(weights.shape==(n,n) and np.allclose(weights,weights.T) and np.all(weights>=0),"Invalid graph weights")
    idx=np.flatnonzero(weights.sum(axis=1)>0)
    if not len(idx): return [],0.
    w=weights[np.ix_(idx,idx)].astype(float).copy();d=w.sum(axis=1);m=d.sum()/2
    k=len(d); groups={i:[int(idx[i])] for i in range(k)}
    gain=w/m-np.outer(d,d)/(2*m*m);np.fill_diagonal(gain,-np.inf)
    active=np.ones(k,bool)
    while True:
        i,j=np.unravel_index(np.argmax(gain),gain.shape)
        if gain[i,j]<=1e-14: break
        require(i!=j and active[i] and active[j],"Invalid cluster merge")
        if i>j: i,j=j,i
        groups[i]+=groups.pop(j); d[i]+=d[j];d[j]=0
        w[i]+=w[j];w[:,i]=w[i];w[i,i]=0;w[j]=0;w[:,j]=0
        active[j]=False;gain[j,:]=-np.inf;gain[:,j]=-np.inf
        new=w[i]/m-d[i]*d/(2*m*m);new[~active]=-np.inf;new[i]=-np.inf
        gain[i,:]=new;gain[:,i]=new
    clusters=list(groups.values())
    Q=0.
    for g in clusters:
        Q+=weights[np.ix_(g,g)].sum()/(2*m)-(weights[g].sum()/(2*m))**2
    return clusters,float(Q)

def saverunner(raw,z):
    """Published SAveRUNNER steps 2–6. Graph is patient-module x drug.
    Only significant proximal links included; no link gets score zero.
    Cluster penalty uses proportion of vertices in the non-isolated graph.
    """
    n,m=raw.shape
    require(np.isfinite(raw).all() and np.max(raw)>0,"Invalid distance")
    sim=np.where(z<=Z_CUT,np.maximum(0.,1.-raw/raw.max()),0.)
    w=np.zeros((n+m,n+m));w[:n,n:]=sim;w[n:,:n]=sim.T
    clusters,Q=greedy_clusters(w)
    adjusted=sim.copy(); rec=[]
    n_active=int((w.sum(axis=1)>0).sum())
    for k,g in enumerate(clusters):
        inside=float(w[np.ix_(g,g)].sum()/2)
        outside=float(w[g].sum()-2*inside)
        penalty=len(g)/n_active
        qc=inside/(inside+max(0.,outside)+penalty)
        ii=[x for x in g if x<n]; jj=[x-n for x in g if x>=n]
        if ii and jj: adjusted[np.ix_(ii,jj)]*=1+qc
        rec.append(dict(cluster=k,n_nodes=len(g),n_profiles=len(ii),n_drugs=len(jj),qc=qc))
    score=np.where(sim>0,expit(10*(adjusted-adjusted.max()/2)),0.)
    return score,rec,Q,int((sim>0).sum())

def make_transition(path,nodes,degree):
    ed=pd.read_csv(path,sep="\t",dtype=str)
    c={x.lower():x for x in ed}
    a=c.get("genea",c.get("protein1",ed.columns[0]));b=c.get("geneb",c.get("protein2",ed.columns[1]))
    ed=ed[[a,b]].dropna();look={x:i for i,x in enumerate(nodes)}
    u=ed[a].map(look);v=ed[b].map(look);ok=u.notna()&v.notna()&u.ne(v)
    u=u[ok].to_numpy(int);v=v[ok].to_numpy(int);n=len(nodes)
    g=coo_matrix((np.ones(2*len(u)),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    g.data[:]=1.
    require(np.array_equal(np.diff(g.indptr),degree),"PPI degrees differ from validated LCC")
    return (g@diags(1/degree)).tocsr()

def rwr(transition,targets,tol=1e-11):
    n=transition.shape[0]; seeds=np.zeros((n,len(targets)),dtype=np.float64)
    for i,t in enumerate(targets): seeds[t,i]=1/len(t)
    x=seeds.copy()
    for it in range(1,201):
        nxt=(1-RESTART)*(transition@x)+RESTART*seeds
        err=float(np.max(np.abs(nxt-x).sum(axis=0)))
        x=nxt
        if err<tol: break
    require(err<tol and np.allclose(x.sum(axis=0),1,atol=1e-10) and np.min(x)>=0,"RWR convergence/mass check failed")
    return x,it,err

def enrichment_score(transition,modules,targets):
    n=transition.shape[0]; k=max(1,int(np.floor(n*TOP_FRAC)))
    mod=np.zeros((len(modules),n),dtype=np.int32)
    for i,t in enumerate(modules):mod[i,t]=1
    lengths=mod.sum(axis=1)
    scores=np.empty((len(modules),len(targets)));hits=np.empty(scores.shape,int)
    maxerr=0.;maxit=0
    for j in range(0,len(targets),32):
        t=targets[j:j+32];x,it,err=rwr(transition,t)
        # Stable index ordering (cache sorted by gene name) resolves score ties.
        for l in range(len(t)):
            top=np.argsort(-x[:,l],kind="stable")[:k]
            h=mod[:,top].sum(axis=1)
            hits[:,j+l]=h
            prob=hypergeom.logsf(h-1,n,lengths,k)
            scores[:,j+l]=-prob/np.log(10)
        maxerr=max(maxerr,err);maxit=max(maxit,it)
        if j==0 or j+32>=len(targets) or j%128==0: print(f"RWR {min(j+32,len(targets))}/{len(targets)}",flush=True)
    require(np.isfinite(scores).all(),"Nonfinite enrichment")
    return scores,hits,k,maxit,maxerr

def self_test():
    from scipy.sparse import csr_matrix
    w=np.array([[0,3,.01,0],[3,0,0,.01],[.01,0,0,3],[0,.01,3,0.]])
    cl,q=greedy_clusters(w)
    require({frozenset(c) for c in cl}=={frozenset([0,1]),frozenset([2,3])} and q>0,"Cluster self-test failed")
    raw=np.array([[1.,3.,4.],[4.,3.,1.]])
    z=np.array([[-2.,0,0],[0,0,-2.]])
    s,c,q,e=saverunner(raw,z)
    require(e==2 and s[0,0]>0 and s[1,2]>0 and (s[z>Z_CUT]==0).all(),"SAveRUNNER self-test failed")
    g=np.array([[0,1,0],[1,0,1],[0,1,0]],float)
    tr=g/g.sum(axis=0)
    x,it,err=rwr(csr_matrix(tr),[np.array([0]),np.array([1,2])])
    seed=np.array([[1,0],[0,.5],[0,.5]])
    want=np.linalg.solve(np.eye(3)-(1-RESTART)*tr,RESTART*seed)
    require(np.max(abs(x-want))<1e-10,"RWR linear-solve parity failed")
    print("SELF-TEST PASS: modularity, threshold, QC adjustment, diffusion")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--n-null",type=int,default=1000)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--cache",type=Path,default=ROOT/"08_cache/ppi_lcc")
    p.add_argument("--features",type=Path,default=ROOT/"02_experiments/pooled_proximity_full")
    p.add_argument("--ranking",type=Path,default=ROOT/"03_results/pooled_ranking_evaluation")
    p.add_argument("--labels",type=Path,default=ROOT/"03_results/clinical_labels/fold_labels.csv.gz")
    p.add_argument("--degs",type=Path,default=Path("work/degs_per_patient"))
    p.add_argument("--ppi",type=Path,default=Path("data/ppi_edges.tsv"))
    p.add_argument("--targets",type=Path,default=Path("data/drug_targets.tsv"))
    p.add_argument("--d-script",type=Path,default=Path(__file__).with_name("07d_pooled_proximity.py"))
    p.add_argument("--e-script",type=Path,default=Path(__file__).with_name("07e_pooled_ranking_evaluation.py"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.self_test:self_test();return
    require(a.n_null>=2 and (a.pilot or a.n_null==1000),"Full run requires 1000 nulls")
    if a.out is None:a.out=ROOT/"03_results"/("network_benchmark_pilot" if a.pilot else "network_benchmark")
    a.out.mkdir(parents=True,exist_ok=True)
    require(not (a.out/"run_info.json").exists(),"Completed output exists; choose a new --out")
    start=time.time();hashes={}
    def record(f):
        k=str(f)
        if k not in hashes: hashes[k]=sha(f)
        return hashes[k]
    require(record(a.d_script)==D_SHA and record(a.e_script)==E_SHA,"Used scripts differ from verified versions")
    d=load(a.d_script,"step07d");e=load(a.e_script,"step07e")
    di=read_json(a.features/"run_info.json");ei=read_json(a.ranking/"run_info.json")
    record(a.features/"run_info.json");require(record(a.ranking/"run_info.json")==E_RUN_SHA,"07e run differs from reviewed archive")
    require(di["status"]==ei["status"]=="PASS" and di["n_profiles"]==129 and di["n_null"]==1000 and ei["n_patients"]==43 and ei["script_sha256"]==E_SHA,"Incomplete source runs")
    cfg=a.features/"checkpoint_config.json"
    require(record(cfg)==di["config_sha256"]==D_CONFIG,"07d config mismatch")
    dc=read_json(cfg);require(dc["seed"]==SEED and not dc["pilot"],"Unexpected null config")
    dknown={normpath(k):v for k,v in dc["inputs_sha256"].items()}
    eknown={normpath(k):v for k,v in ei["input_sha256"].items()}
    eo={normpath(k):v for k,v in ei["output_sha256"].items()}
    def check(f,known):
        key=normpath(f)
        m=[v for k,v in known.items() if k==key or key.endswith("/"+k) or k.endswith("/"+key)]
        require(len(m)==1 and m[0]==record(f),f"Source hash mismatch: {f}")
    for f in (a.ppi,a.targets,a.cache/"nodes.npy",a.cache/"degree.npy",a.cache/"dist.npy",a.cache/"meta.json"):check(f,dknown)
    check(a.labels,eknown)
    require(sha(a.ppi)==d.PPI_SHA,"PPI fingerprint mismatch")
    for name,digest in di["output_sha256"].items():
        require(record(a.features/name)==digest,"07d output hash mismatch: "+name)
    for name in ("per_patient.csv","summary.csv","outer_refit_checks.csv"):
        require(record(a.ranking/name)==eo[name],"07e output hash mismatch: "+name)
    pc=pd.read_csv(a.features/"profile_checks.csv").set_index("profile")
    require(len(pc)==129 and pc.index.is_unique and (pc.n_scored==884).all(),"Invalid 07d profile checks")
    ids=sorted(x.split("__")[0] for x in pc.index if x.endswith("__individual"))
    require(len(ids)==43,"Expected 43 individual profiles")
    if a.pilot:ids=ids[:3]
    nodes=np.load(a.cache/"nodes.npy",allow_pickle=False)
    degree=np.load(a.cache/"degree.npy",allow_pickle=False)
    m=np.load(a.cache/"dist.npy",allow_pickle=False,mmap_mode="r")
    require(m.shape==(9823,9823) and m.max()==14 and len(nodes)==9823,"Invalid distance cache")
    matrix=np.asarray(m,dtype=np.uint8);del m
    look={g:i for i,g in enumerate(nodes)}
    bounds=np.unique(np.quantile(degree,np.linspace(0,1,11)))
    mem=np.searchsorted(bounds[1:-1],degree,side="right");bins=[np.flatnonzero(mem==i) for i in range(int(mem.max())+1)]
    targets=pd.read_csv(a.targets,sep="\t",dtype=str,keep_default_na=False)
    targets=targets[targets.drug.ne("")&targets.target.ne("")].groupby("drug").target.agg(set).to_dict()
    frames=[];A=[];names=None;mapped=None
    for pid in ids:
        f=a.features/f"features_{pid}__individual.parquet"
        require(record(f)==pc.loc[pid+"__individual","feature_sha256"],"Individual feature hash mismatch")
        fr=pd.read_parquet(f).sort_values("drug").reset_index(drop=True)
        if names is None:
            names=fr.drug.to_numpy();mapped=fr.prox_z.notna().to_numpy()
        require(len(fr)==10755 and fr.drug.is_unique and np.array_equal(names,fr.drug) and np.array_equal(mapped,fr.prox_z.notna()),"Candidate mismatch")
        f=a.degs/f"DEGs_{pid}.tsv";check(f,dknown);df=pd.read_csv(f,sep="\t",keep_default_na=False)
        cols={c.lower():c for c in df};x=df.set_index(cols["gene"])[cols["logfc"]].astype(float)
        module=set(x.nlargest(150).index)|set(x.nsmallest(150).index)
        ai=np.array(sorted(look[g] for g in module if g in look),dtype=np.int64)
        require(len(ai)==pc.loc[pid+"__individual","module_lcc"] and len(module)==300,"Module mismatch")
        A.append(ai);frames.append(fr)
    B=[np.array(sorted(look[g] for g in targets.get(n,set()) if g in look),dtype=np.int64) for n in names]
    require(np.array_equal(mapped,[bool(len(b)) for b in B]) and mapped.sum()==884,"Target mapping mismatch")
    ix=np.flatnonzero(mapped)
    if a.pilot:
        ix=np.array(sorted(ix,key=lambda i:(len(B[i]),names[i])))[np.linspace(0,len(ix)-1,20,dtype=int)]
    B=[B[i] for i in ix];drugnames=names[ix]
    ah=[d.hist(x,mem,len(bins)) for x in A];bh=[d.hist(x,mem,len(bins)) for x in B]
    au=sorted(set(ah));bu=sorted(set(bh));ai=np.array([au.index(h) for h in ah]);bi=np.array([bu.index(h) for h in bh])
    # Verify forward observed distances against 07d, independently compute
    # standard published target-to-disease direction.
    raw=np.empty((len(A),len(B)));forward=raw.copy()
    for i,mod in enumerate(A):
        near=matrix[mod].min(axis=0)
        for j,b in enumerate(B): raw[i,j]=near[b].mean()
    for j,b in enumerate(B):
        near=matrix[b].min(axis=0)
        for i,mod in enumerate(A): forward[i,j]=near[mod].mean()
    archived=np.stack([fr.iloc[ix].prox_raw.to_numpy() for fr in frames])
    ferr=float(np.max(np.abs(forward-archived)));require(ferr<1e-10,"Historical forward parity failed")
    config=dict(pilot=a.pilot,n_null=a.n_null,seed=SEED,backend=a.backend,patients=ids,drugs=drugnames.tolist(),
        module_histograms=au,target_histograms=bu,inputs=hashes.copy(),script_sha256=sha(Path(__file__)),numpy=np.__version__,scipy=scipy.__version__)
    config=json.loads(json.dumps(config));cp=a.out/"checkpoint_config.json"
    if cp.exists():require(read_json(cp)==config,"Checkpoint config changed; choose fresh out")
    else:save_json(cp,config)
    draws=[d.sample_sets(h,bins,a.n_null,SEED,"target") for h in bu]
    engine=d.Engine(matrix,a.backend,draws)
    null_dir=a.out/"null_groups";null_dir.mkdir(exist_ok=True)
    mu=np.empty((len(au),len(bu)));sd=mu.copy();err=0.
    for j,h in enumerate(au):
        cpj=null_dir/f"module_{j:03d}.npz"
        if cpj.exists():
            with np.load(cpj,allow_pickle=False) as q:
                u,s,errj=q["mu"],q["sd"],float(q["parity"])
        else:
            aa=d.sample_sets(h,bins,a.n_null,SEED,"module")
            u,s,vals=engine.moments(aa);errj=0.
            if a.pilot or j in (0,len(au)-1):
                check_ix=range(len(bu)) if a.pilot else sorted(set([0,len(bu)-1]))
                for i in check_ix:
                    exact=d.direct(matrix,draws[i],aa)
                    errj=max(errj,float(np.max(np.abs(vals[i]-exact))))
                    require(errj<1e-12 and abs(u[i]-exact.mean())<1e-12 and abs(s[i]-exact.std())<1e-12,"Reverse null parity failed")
            save_npz(cpj,mu=u,sd=s,parity=errj)
        require(u.shape==s.shape==(len(bu),) and np.isfinite(u).all() and np.isfinite(s).all() and (s>0).all() and errj<1e-12,"Invalid reverse null block")
        mu[j]=u;sd[j]=s;err=max(err,errj)
        print(f"Target-to-disease null module {j+1}/{len(au)}",flush=True)
    del engine,draws
    Nmu=mu[ai[:,None],bi[None,:]];Nsd=sd[ai[:,None],bi[None,:]]
    z=(raw-Nmu)/Nsd
    sv,clusters,Q,edges=saverunner(raw,z)
    tr=make_transition(a.ppi,nodes,degree)
    rwe,hits,k,maxit,rerr=enrichment_score(tr,A,B)
    values=[]
    for i,pid in enumerate(ids):
        for j,n in enumerate(drugnames):
            values.append(dict(patient=pid,drug=n,closest_raw=raw[i,j],closest_z=z[i,j],null_mean=Nmu[i,j],null_sd=Nsd[i,j],
                               saverunner=sv[i,j],rwr_enrichment=rwe[i,j],rwr_overlap=int(hits[i,j])))
    pd.DataFrame(values).to_csv(a.out/"network_scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(clusters,columns=["cluster","n_nodes","n_profiles","n_drugs","qc"]).to_csv(a.out/"clusters.csv",index=False)
    outputs=[a.out/"network_scores.csv.gz",a.out/"clusters.csv"]
    if not a.pilot:
        lab=pd.read_csv(a.labels,keep_default_na=False)
        ol=lab[lab.inner_patient.eq("")];ref=set(ol.drug);sy=np.isin(names,list(ref)).astype(int)
        require(sy.sum()==17 and sy[mapped].sum()==16,"Reference mismatch")
        rows=[];old=pd.read_csv(a.ranking/"per_patient.csv")
        old=old[old.profile_scope.eq("individual")].set_index(["patient","endpoint","method"])
        for i,pid in enumerate(ids):
            # No comparator is fed labels. Read frozen prior/EN/blend from 07e.
            fr=frames[i]
            scores=dict(guney_closest=-z[i],saverunner=sv[i],rwr_enrichment=rwe[i])
            expanded={}
            for method,s in scores.items():
                v=np.full(len(names),float(s.min()-1) if method=="guney_closest" else 0.)
                v[ix]=s;expanded[method]=v
            expanded.update(disease_direction_proximity=-fr.prox_z.fillna(fr.prox_z.max()+1).to_numpy(),
                            reversal_only=fr.reversal_score.to_numpy(),jaccard_only=fr.jaccard.to_numpy(),
                            target_count=fr.n_targets_hit.to_numpy(),ppi_coverage=mapped.astype(float))
            for mode in ("shared","compat"):
                fn=f"predictions/{mode}_{pid}.parquet";f=a.ranking/fn
                require(record(f)==eo[fn],"07e prediction hash mismatch")
                pred=pd.read_parquet(f)
                j=np.searchsorted(names,pred.drug.to_numpy())
                require(np.array_equal(names[j],pred.drug.to_numpy()),"Prediction drug mismatch")
                if mode=="shared":require(len(j)==10755 and np.array_equal(pred.label,sy),"Shared label mismatch")
                else:
                    t=ol[(ol.outer_patient==pid)&(ol.patient_id==pid)&ol.compatibility_label.ge(0)].sort_values("drug")
                    require(len(j)==10 and mapped[j].all() and np.array_equal(pred.drug,t.drug) and np.array_equal(pred.label,t.compatibility_label),"Compatibility label mismatch")
                y=pred.label.to_numpy()
                sc={n:v[j] for n,v in expanded.items()}
                for scope in ("individual","cohort","subgroup"):
                    for meth in ("prior","en","blend"):
                        sc[f"proposed_{scope}_{meth}"]=pred[f"{scope}_{meth}"].to_numpy()
                eps=[("shared_all",np.ones(len(j),bool)),("shared_mapped",mapped[j])] if mode=="shared" else [("compat",np.ones(len(j),bool))]
                for ep,keep in eps:
                    for name,s in sc.items():
                        met=e.metrics(y[keep],s[keep],names[j][keep],mode=="shared")
                        if name.startswith("proposed_individual_"):
                            meth=name.split("_")[-1];orig=old.loc[(pid,ep,meth)]
                            for col in ("auc","ap"):
                                require(np.isclose(met[col],orig[col],atol=1e-12,rtol=0,equal_nan=True),"07e metric parity failed")
                        rows.append(dict(patient=pid,endpoint=ep,method=name,**met))
        frame=pd.DataFrame(rows)
        require(len(frame)==43*3*17 and not frame.duplicated(["patient","endpoint","method"]).any(),"Incomplete or duplicate metric rows")
        require(frame[frame.endpoint.eq("compat")].groupby("method").auc.count().eq(28).all(),"Compatibility evaluability mismatch")
        summary=frame.groupby(["endpoint","method"]).agg(n_patients=("patient","size"),n_evaluable=("auc","count"),
            mean_auc=("auc","mean"),median_auc=("auc","median"),mean_ap=("ap","mean"),median_ap=("ap","median")).reset_index()
        for c in ("hit10","hit25","hit50","tie_expected_hit10","tie_expected_hit25","tie_expected_hit50"):
            summary=summary.merge(frame.groupby(["endpoint","method"])[c].mean().rename(c).reset_index(),on=["endpoint","method"])
        comp=[]
        for ep,g in frame.groupby("endpoint"):
            piv=g.pivot(index="patient",columns="method",values="auc")
            for prop in ("proposed_individual_prior","proposed_individual_blend"):
                for ctrl in ("guney_closest","saverunner","rwr_enrichment"):
                    x=(piv[prop]-piv[ctrl]).dropna().to_numpy()
                    comp.append(dict(endpoint=ep,proposed=prop,comparator=ctrl,n=len(x),mean_delta=float(x.mean()),
                        median_delta=float(np.median(x)),wins=int((x>1e-12).sum()),losses=int((x< -1e-12).sum()),ties=int((np.abs(x)<=1e-12).sum()),
                        nominal_p=float(wilcoxon(x).pvalue) if (x!=0).any() else np.nan))
        comp=pd.DataFrame(comp);comp["holm_exploratory"]=e.holm(comp.nominal_p)
        for name,table in (("per_patient.csv",frame),("summary.csv",summary),("paired_comparisons.csv",comp)):
            f=a.out/name;table.to_csv(f,index=False);outputs.append(f)
        print(summary[["endpoint","method","median_auc","mean_auc","mean_ap","hit25"]].to_string(index=False))
    info=dict(status="PASS",scope="pilot feature checks; no metrics" if a.pilot else "full same-data benchmark",
        patients=len(ids),mapped_drugs=len(B),nulls=a.n_null,reverse_null_parity=err,forward_distance_parity=ferr,
        saverunner_edges=edges,saverunner_clusters=len(clusters),saverunner_modularity=Q,
        rwr_top_gene_count=k,rwr_max_iterations=maxit,rwr_max_l1_residual=rerr,elapsed_seconds=time.time()-start,
        sources=["Guney et al., Nat Commun (2016), doi:10.1038/ncomms10331",
                 "Fiscon et al., PLoS Comput Biol (2021), doi:10.1371/journal.pcbi.1008686",
                 "Personalized prediction of anticancer potential of non-oncology drugs through learning from genome derived molecular pathways, npj Precision Oncology (2025), doi:10.1038/s41698-025-00813-z"],
        limitations=["Primary endpoint shared_mapped: identical 884 LCC-mapped compounds and 16 reference approvals; shared_all is supplementary because network-only methods cannot score 9871 candidates. Unmapped Guney/disease-direction proximity ranked below all mapped scores; absent SAveRUNNER edges and zero RWR enrichment are tied at zero.",
        "Guney target-to-disease closest distance uses the same frozen graph and degree-quantile null scheme as 07d, not original interactome or exact original degree-binning implementation. Same seed streams reused with roles exchanged.",
        "SAveRUNNER adaptation: all 43 unlabeled individual patient modules are disease vertices; 884 compounds are drug vertices. Greedy positive modularity gains, threshold -1.65, QC penalty based on non-isolated vertices, c=10; no association labels. Transductive unsupervised graph, not an inductive held-out fitted method or official R package reproduction.",
        "RWR enrichment is the published 2025 CHANCE screening component adapted to expression modules/STRING, restart=.7, floor(top 4.4%), one-sided hypergeometric p ranked by -log10(p); not full CHANCE (requires mutation and drug-response data). No learned enrichment threshold on this cohort.",
        "Frozen 07e comparisons retain their original scoring and training; pooled variants serve as context. Compatibility is a receptor-rule proxy with 28 evaluable patients; shared approvals are not treatment responses. Paired p-values exploratory, not independent.",
        "Pilot uses three profiles and 20 selected compounds only for numerical tests; no performance estimates."],
        command=sys.argv,script_sha256=sha(Path(__file__)),input_sha256=hashes,output_sha256={f.name:sha(f) for f in outputs},
        versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    save_json(a.out/"run_info.json",info)
    print(json.dumps({k:v for k,v in info.items() if k!="input_sha256"},indent=2))
    print("CHECKS PASSED — Step 08a "+("pilot" if a.pilot else "full benchmarking"),flush=True)
if __name__=="__main__":main()
