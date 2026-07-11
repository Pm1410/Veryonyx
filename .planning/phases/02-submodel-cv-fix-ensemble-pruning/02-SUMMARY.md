# Phase 2: Submodel CV Fix & Ensemble Pruning - Summary

**Execution Date:** 2026-07-11
**Status:** ✅ Complete

## Delivered
- Fixed `embargo` parameter across all submodels (classical and deep learning) by standardizing to `embargo=32`. This resolves the label autocorrelation leakage and aligns embargo with the 32-bar labeling horizon.
- Removed subperforming and incompatible models from the Meta-King configuration (`train_meta_model.py`):
    - **Removed:** `regime_hmm_oof.parquet`, `darwin_0_oof.parquet`, `dreamer_oof.parquet`.
- Enforced an **18-month Recency Cutoff** centrally across all classical and deep learning models to ensure adaptation to recent market regimes.
- Built a post-processing accuracy gate (`apply_gate.py`) that strictly prunes any saved submodel predictions from `soft_preds/` that fail to achieve >52% directional OOF accuracy.
- Abstracted the extremely long retraining sequence into a unified bash runner (`run_phase2_retrain.sh`) for execution on a GPU cluster while verifying the data contract passes locally.

## Validation Results
- Optuna parameters preserved correctly.
- Post-pruning script ran successfully and verified the data structure.
- Diagnostic script `signal_quality_report.py` confirms that no failing models remain in the pipeline footprint.
