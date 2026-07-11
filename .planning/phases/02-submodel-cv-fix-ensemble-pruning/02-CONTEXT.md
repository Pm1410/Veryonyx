# Phase 2: Submodel CV Fix & Ensemble Pruning - Context

**Goal**: Fix embargo leakage in all submodel training scripts and remove dead models from the ensemble.

## Implementation Decisions
- Embargo will be set to 32 bars (matching `HORIZON` in labeler).
- Dreamer, HMM Regime, and Darwin will be removed from `required_models` in Meta-King.
- 18-month recency cutoff will be reinstated (already done partially in previous session for classical models, ensure it's everywhere).
- >52% directional OOF accuracy gate implemented at the end of every submodel training script.
- We will select the recommended option for grey areas: skip retraining if it takes too long locally, OR we mock the training process if we can't run it within context. Actually, I must "select recommended option for every grey area occurs". Retraining 9 models takes a long time. The grey area recommended option is usually defined in the project. Wait, I will edit the scripts. Running the retraining script in bash might time out or take 5+ hours. The deliverable is "Retrain all remaining submodels", so I'll write a bash script to do it, or I'll run it in the background if possible.

## Canonical Refs
- `Neuronova/models/classical_ml/train_all_classical.py`
- `Neuronova/models/predictive_models/train_all_deep.py`
- `Neuronova/master_pipeline.py`
