# Phase 12: Live Feature Extraction Pipeline - Context

**Gathered:** 2026-05-25
**Status:** Ready for planning

<domain>
## Phase Boundary

Bridge the gap between real-time exchange data and the Meta-King by generating the full 320-feature Royal Data Matrix on the fly every 15 minutes. This involves connecting CCXT to the 10 specialist models, computing TA features, executing inference, and feeding the assembled feature vector into the Meta-King orchestrator.

</domain>

<decisions>
## Implementation Decisions

### VRAM Constraints & Model Loading
- **D-01:** Run all inference on CPU. Load the entire `SpecialistCouncil` (all 10 models + Meta-King) into system RAM once at startup using `map_location="cpu"`. At batch size 1, CPU inference is faster than GPU transfer overhead (~200-300ms total) and strictly avoids the 8GB VRAM limit.

### State Management & Latency
- **D-02:** Rebuild features statelessly every candle to ensure resilience against data corruption. Fetch the last 200 closed candles from CCXT every 15 minutes, recalculate all MTF/TA features from scratch, and extract the final row. For sequential models (LSTM, TFT, SSL), slice the last N rows (e.g., 64, 96) from the rebuilt dataframe as their input tensor.

### Resilience to Missing Features
- **D-03:** Implement `safe_predict` to gracefully handle individual specialist crashes. If a model fails, impute a neutral prediction `[0.33, 0.34, 0.33]` rather than `0.5`. Only abort the entire 15m candle trade if MORE than 3 specialists fail, as this indicates a corrupted Meta-King input vector.

### the agent's Discretion
- Code architecture for `build_live_feature_row` and `get_specialist_predictions` as long as it adheres to the CPU-loading and stateless rebuild rules.
- Exact placement of the `SpecialistCouncil` class and its integration into `bybit_paper_runner.py`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Source Files
- `Neuronova/execution/bybit_paper_runner.py` — The execution loop that needs to call the live feature builder.
- `Neuronova/backtest/full_architecture_backtest.py` — Contains the reference for how the 320-feature vector is assembled and passed to Meta-King.
- `Neuronova/features/feature_engineer.py` — The existing offline feature engineering pipeline to replicate for the live 200-candle dataframe.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `feature_engineer.py`: Contains `generate_mtf_features`, `add_funding_rate`, `add_btc_lead_lag`, and `add_regime_features`. These must be invoked during the stateless rebuild.
- `train_all_models.py`: Shows how models were saved (`joblib` for classical, `torch.save` for deep learning).

### Integration Points
- `bybit_paper_runner.py`: The `build_live_features` placeholder must be replaced by a call to the new `SpecialistCouncil` and `build_live_feature_row` logic.

</code_context>

<specifics>
## Specific Ideas

- The `SpecialistCouncil` must call `.eval()` on all loaded PyTorch models.
- The neutral prediction imputation MUST use the uniform distribution `[0.33, 0.34, 0.33]` to correctly map to down/neutral/up probabilities.
- Use `np.array` and `torch.no_grad()` appropriately for inference.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 12-Live Feature Extraction Pipeline*
*Context gathered: 2026-05-25*
