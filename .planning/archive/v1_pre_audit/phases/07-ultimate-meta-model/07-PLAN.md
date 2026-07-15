# Phase 7: Ultimate Meta Model (King)

## Objectives
- Ingest all columns from `labelled.parquet`.
- Aggregate OOF soft predictions from the 16 specialist models without leakage.
- Train the Meta‑King ensemble using the full feature matrix.
- Produce `king_oof` artifacts for backtesting.
- Integrate the meta‑model into the prediction section of the architecture.

## Tasks
- [ ] Implement data ingestion pipeline.
- [ ] Validate OOF prediction alignment.
- [ ] Train and evaluate meta‑model.
- [ ] Generate backtesting artifacts.

## Acceptance Criteria
- Feature matrix contains all columns from `labelled.parquet`.
- No data leakage across specialist model predictions.
- `king_oof` files are generated and pass integrity checks.
