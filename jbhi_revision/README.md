# Breast cancer drug-prioritization: revision source code

This public code-only supplement preserves the historical repository and provides source scripts for the revised computational workflow. The private research archive contains the complete original scripts, exact input/output receipts, archived results, and reporting tools. No result tables, numerical figure data, patient-linked files, raw data, peer-review documents, or paper files are included here.

## Scope and prerequisites

The workflow compares individualized breast cancer drug rankings to pooled-profile and alternative ranking methods on the development cohort and independent external expression datasets. Shared approval labels evaluate agreement with existing indications, not observed clinical benefit. Receptor-related evaluation is a compatibility assessment, not a clinical eligibility or treatment-response claim.

Source data: GEO GSE15852 (development), GSE70905 and GSE70947 (external); TCGA-BRCA via GDC; LINCS L1000 GSE92742 (MCF7 Level-5 MODZ); DGIdb v3 and the archived STRING v12.0 physical association network (confidence >= 0.7). Retrieve datasets from the original providers subject to their access and reuse terms. The exact historical inputs and intermediate artifacts are required for the archived workflow.

- https://www.ncbi.nlm.nih.gov/geo/
- https://portal.gdc.cancer.gov/
- https://string-db.org/
- https://www.dgidb.org/

The original analysis used Python 3.10.18 with CUDA-enabled PyTorch 2.5.1+cu124. The requirements files record observed package versions; they are not a fully tested installation lockfile. On Windows, the original research environment was named repurpose-revision. Read the scripts' CLI help and configuration before running them in an isolated copy of the original project. Do not overwrite the historical archive.

## Workflow

1. Audit and correct network proximity (04c--04f), then compare normalization and feature variants and build receptor-expression proxy compatibility rules (05a--05c).
2. Nested leave-one-patient-out evaluation (06a_v3); compare cohort/subgroup and drug-propensity controls (07a); construct donor-only pooled signatures (07b_v2) and corresponding reversal, overlap and proximity values (07c_v2, 07d); evaluate matched rankings (07e).
3. Compare network benchmarks (08a), adapted CMap/LINCS transcriptomic retrieval methods (08b), and adapted DrSim-style reference-only learned similarity (08c). Preserve the verified LINCS consensus and cache repair.
4. Audit external metadata and paired expression eligibility (09a--09c); construct harmonized paired log contrasts (09d_v2); freeze development scoring (09e); generate external scores before accessing outcome labels (09f); evaluate frozen scores (09g). Do not select weights using external results.
5. Independently audit external results (09h), consolidate evidence (10a), and assess a fixed development-only weight grid (10c).

This is a **partial public source release**, not the entire reproducibility archive or a standalone end-to-end pipeline. The following original scripts are withheld from this code-only release because they contain archived patient-specific identifiers or are private audit/consolidation tools:

- 04c_proximity_revision_pilot.py
- 04e_recompute_proximity_gpu.py
- 07b_prepare_pooled_signatures_v2.py
- 07d_pooled_proximity.py
- 09b_external_eligibility.py
- 09h_external_results_audit.py
- 10a_consolidate_revision_evidence.py


Reporting scripts, derived outputs, and input/output receipt manifests remain in the private research archive. The retained public scripts are byte-identical to the corresponding archived scripts. Some dependencies on withheld scripts or exact frozen intermediate files cannot be satisfied by this public folder alone. The original root scripts are not changed. The historical LINCS script retained in historical_dependencies is the verified historical version and is not a replacement for the root copy.

## Check the source release

Run from this directory:

    python verify_sources.py

This checks the public files against SHA256SUMS; it does not download data, run the models, validate the numerical manuscript results, or certify a clean from-raw-data rebuild. Retain all archived inputs and receipts for full private reproducibility. No new computational result is produced by this release.
