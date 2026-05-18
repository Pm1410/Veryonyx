---
last_mapped_commit: "unknown"
---
# Technical Concerns & Debt

## Known Issues
- **Data Leakage & Pathing:** Historical issues with path mismatches (`PROJECT_ROOT` vs `NEURONOVA_ROOT`) and target columns leaking into feature sets.
- **Model Stability:** Occasional training failures or missing features in the Meta-King assembly (e.g. only 249 features instead of expected 340+ from 10 models).
- **Execution Deadlocks:** Previously identified issues in cross-thread communication and deprecated LLM model endpoints.

## Maintenance Areas
- Keeping deep learning models synchronized with the rest of the pipeline regarding OOF output shapes.
- Managing the storage space and structure for model artifacts inside `models/trained/`.
