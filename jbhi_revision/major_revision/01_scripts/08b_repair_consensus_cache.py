"""One-time Step 08b cache encoding migration for the verified 27 Dec 2026 pilot.
Never unpickles anything, never reads GCTX, never changes original files.
Use from project root, with the original 08b script in the same script folder.
"""
import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("major_revision")
OLD = ROOT/"08_cache/lincs_consensus"
NEW = ROOT/"08_cache/lincs_consensus_unicode"
EXPECTED_SCRIPT = "9ae4706165bd1f304d28e7bb159ab7b2583182010cbebb6f74ac136fcd5ac5ca"
EXPECTED_MANIFEST = "70e5efbdc1c447e4974c8a4bc2c81048e1309dc1b2b9a373a9f8e8c0ef629d23"
EXPECTED_MATRIX = "94463c12f09cb3175af4d2f198fbc89e83589413a1a1b2774a7f613ddfb57156"

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def copy_unicode_matrix(old, new, D, genes, drugs):
    # Original matrix is already proven and the original script saved the
    # exact frozen axes. Re-derive those axes from hash-pinned inputs instead
    # of deserializing object arrays. Only the storage encoding changes.
    with new.open("xb") as fp:
        np.savez_compressed(fp, consensus=D,
                            genes=np.asarray(genes,dtype=np.str_),
                            drugs=np.asarray(drugs,dtype=np.str_))
    with np.load(new,allow_pickle=False) as q:
        require(q["genes"].dtype.kind=="U" and q["drugs"].dtype.kind=="U","Unicode conversion failed")
        require(np.array_equal(q["genes"],genes) and np.array_equal(q["drugs"],drugs),"Axis encoding changed values")
        require(q["consensus"].dtype==D.dtype and np.array_equal(q["consensus"],D),"Consensus changed during migration")

def self_test():
    with tempfile.TemporaryDirectory() as p:
        p=Path(p);old=p/"old.npz";new=p/"new.npz"
        D=np.array([[1.,2.],[3.,4.]])
        g=np.array(["g1","g2"],dtype=object);d=np.array(["drug1","drug2"],dtype=object)
        np.savez_compressed(old,consensus=D,genes=g,drugs=d)
        with np.load(old,allow_pickle=False) as q:
            require(np.array_equal(q["consensus"],D),"Numeric archive load failed")
        copy_unicode_matrix(old,new,D,g,d)
    print("SELF-TEST PASS — original numeric matrix recovered without pickle; both ID arrays converted to Unicode.")

def main():
    self_test()
    if "--self-test" in sys.argv:return
    script=Path(__file__).with_name("08b_transcriptomic_benchmark.py")
    spec=importlib.util.spec_from_file_location("original_08b",script)
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    require(b.sha(script)==EXPECTED_SCRIPT,"Original 08b script changed")
    require(b.sha(OLD/"run_info.json")==EXPECTED_MANIFEST,"Original cache manifest does not match the successful pilot")
    require(b.sha(OLD/"compound_consensus.npz")==EXPECTED_MATRIX,"Original matrix does not match the successful pilot")
    m=b.read_json(OLD/"run_info.json")
    require(m["status"]=="PASS" and m["script_sha256"]==EXPECTED_SCRIPT,"Unverified source cache")
    for name,h in m["output_sha256"].items():
        require(b.sha(OLD/name)==h,f"Original cache file mismatch: {name}")
    require(not NEW.exists(),f"Destination already exists: {NEW}. Do not overwrite an existing cache.")
    # These are exactly the original 08b CLI defaults; use its own validation.
    a=argparse.Namespace(network=ROOT/"03_results/network_benchmark",
       ranking=ROOT/"03_results/pooled_ranking_evaluation",
       features=ROOT/"02_experiments/pooled_proximity_full",
       pooled=ROOT/"02_experiments/pooled_reversal_overlap",
       degs=Path("work/degs_per_patient"),original=Path("scripts/03_lincs_reversal_cosine.py"),
       e_script=script.with_name("07e_pooled_ranking_evaluation.py"),
       gene_info=b.LINCS/"GSE92742_Broad_LINCS_gene_info_delta_landmark.txt.gz",
       sig_info=b.LINCS/"GSE92742_Broad_LINCS_sig_info.txt.gz",
       pert_info=b.LINCS/"GSE92742_Broad_LINCS_pert_info.txt.gz")
    f=b.load_frozen(a)
    require(f["hashes"]==m["validation_input_sha256"],"Frozen input hashes changed")
    # Only load the numeric array. Object arrays are never deserialized.
    with np.load(OLD/"compound_consensus.npz",allow_pickle=False) as q:
        require(set(q.files)=={"consensus","genes","drugs"},"Unexpected cache layout")
        D=q["consensus"]
    rec,err=b.check_cosine(D,f)
    require(err<=b.COS_TOL,"Recovered matrix failed historical cosine parity")
    archived=pd.read_csv(OLD/"cosine_parity.csv")
    require(rec.patient.equals(archived.patient) and np.allclose(rec[["max_abs_error","mean_abs_error"]],
       archived[["max_abs_error","mean_abs_error"]],rtol=0,atol=1e-12),"Recovered cosine errors differ from original pilot")
    NEW.mkdir(parents=True,exist_ok=False)
    copy_unicode_matrix(OLD/"compound_consensus.npz",NEW/"compound_consensus.npz",D,f["genes"],f["names"])
    for name in ("cosine_parity.csv","signature_manifest.csv.gz"):
        shutil.copy2(OLD/name,NEW/name)
    shutil.copy2(OLD/"run_info.json",NEW/"original_run_info.json")
    migration=dict(status="PASS",scope="Serialization-only repair, no changed scientific values",
        source_cache=str(OLD),destination_cache=str(NEW),
        source_matrix_sha256=EXPECTED_MATRIX,original_manifest_sha256=EXPECTED_MANIFEST,
        migrated_matrix_sha256=b.sha(NEW/"compound_consensus.npz"),
        original_benchmark_script_sha256=EXPECTED_SCRIPT,migration_script_sha256=b.sha(Path(__file__)),
        number_of_patients=43,number_of_drugs=10755,number_of_genes=977,
        numerical_matrix_exactly_equal=True,max_cosine_error=err,
        old_object_arrays_loaded=False,axis_source="Original benchmark's hash-validated frozen gene and drug axes",
        command=sys.argv,numpy_version=np.__version__)
    b.write_json(NEW/"cache_migration.json",migration)
    # Keep original extraction provenance and its script fingerprint; record
    # the new serialization hash and retain the original manifest verbatim.
    m["output_sha256"]={n:b.sha(NEW/n) for n in ("compound_consensus.npz","cosine_parity.csv","signature_manifest.csv.gz","original_run_info.json","cache_migration.json")}
    m["serialization_migration"]=migration
    b.write_json(NEW/"run_info.json",m)
    print(json.dumps(migration,indent=2))
    print("CHECKS PASSED — cache repaired without GCTX extraction or changing any scores.")

if __name__=="__main__":main()
