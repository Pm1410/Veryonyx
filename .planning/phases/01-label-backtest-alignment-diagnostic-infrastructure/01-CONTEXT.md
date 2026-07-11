# Phase 1: Label-Backtest Alignment & Diagnostic Infrastructure - Context

**Gathered:** 2026-07-11
**Status:** Ready for planning

<domain>
## Phase Boundary

Fix the fundamental mismatch between what models are trained to predict and how trades are executed. Build a single diagnostic script that exposes signal quality across all symbols.

</domain>

<decisions>
## Implementation Decisions

### R:R Strategy (Symmetric vs TP-favoring)
- TP-favoring (2:1 R:R, e.g., 2% TP / 1% SL)

### Backtest Friction Calibration
- Calibrate from actual Bybit execution logs immediately

### Diagnostic Report Scope
- Detailed per-model, per-symbol breakdown with confusion matrix

</decisions>

<code_context>
## Existing Code Insights

### Reusable Assets
- `triple_barrier_labels` in `Neuronova/labeling/label_all_features.py` (needs adapting/redesigning per roadmap)
- `Neuronova/backtest/backtest_king.py`

### Established Patterns
- Pydantic models for configuration, pandas for dataframe manipulation.

### Integration Points
- `label_all_features.py` interacts with `feature_engineering.py` output.
- `backtest_king.py` interacts with model predictions.
- `diagnostics/signal_quality_report.py` will read labels and model predictions to calculate OOF accuracy.

</code_context>

<specifics>
## Specific Ideas

No specific requirements — open to standard approaches

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope

</deferred>
