# Reproduction guide

Use the audited project Python 3.11 environment and preserve the source layout recorded in `SOURCE_AUDIT.json`. Verify `protocol/FROZEN_HASHES.json` before computing. Do not substitute another signal-processing implementation. The study code resolves its own directory and imports the audited companion module for signal preparation.

Run these modular entry points in the declared order:

1. `code/study_a_features.py`
2. `code/study_bc_factorial.py`
3. `code/study_d_classification.py`
4. `code/study_e_technical.py`
5. `code/study_f_integration.py`
6. `code/validate_numerics.py`
7. `code/publication_figures.py`
8. `code/build_report.py`

Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for numerical reruns. The one shared 10,000-draw identity-count matrix is `protocol/matched_bootstrap_counts.npz`; recording IDs are stored beside the counts. Feature exports use source identity joins and frozen folds. Scientific settings are never inferred from intermediate scores.

For an independent classifier rerun, use `code/study_d_classification.py --out <new-output-directory>`. The existing `tests/classification_reproduction/` contains all 200 rerun fits: seven CSV outputs and the JSON configuration match byte for byte. All 3,252 regime/base/recording feature combinations were independently re-evaluated against saved numeric values. Mathematical tests use isolated synthetic arrays only.

For a new full reproduction, copy this new study directory to another versioned location before executing its scripts. Preserve the original audited CNN dataset/output paths, protocol and source files. Do not overwrite completed CNN outputs or checkpoints. The frozen protocol hashes cover the design; the final artifact manifest separately covers implementation and all produced evidence.

The HTML report/gallery is intended to open locally with its relative figure paths intact. LaTeX tables are editable fragments for the target journal template. Journal-specific layout and citation styling should be applied when integrating the evidence into a manuscript. This package does not modify the manuscript or submit/publish results.
