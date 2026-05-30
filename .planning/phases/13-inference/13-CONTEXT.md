# Phase 13: Low-Latency Inference & Execution Engine - Context

**Gathered:** 2026-05-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Build the production-grade, real-time inference loop that is the beating heart of the live bot. On every closed 15m candle: (1) enrich a "candle context block" from the previous and current candle, (2) fan out in parallel to all 10 specialist sub-models for soft predictions, (3) hand everything — enriched feature row + all soft preds — to all 4 Meta-King folds for an averaged final directional probability, and (4) issue a BUY/SELL order or HOLD through the Bybit demo API. Exit logic is governed exclusively by the walk-forward-validated `TrailingExitManager`.

</domain>

<decisions>
## Implementation Decisions

### A. Meta-King Ensemble — All Folds
- **D-01:** Load ALL 4 Meta-King folds (`king_fold_0.pkl` through `king_fold_3.pkl`) into RAM at startup for both BTCUSDT and SOLUSDT. At inference time, call `predict_proba()` on each fold and average the resulting probability arrays (`np.mean(probs_list, axis=0)`). This produces a smoother, more stable consensus signal than any single fold. The ~30ms latency overhead is acceptable given the 15m cycle. The `SpecialistCouncil` must be updated to store a `meta_king_folds: list` instead of a single `meta_king` object.

### B. Candle Context Enrichment
- **D-02:** Before the specialist fan-out, build a "candle context block" from the previous and current closed candle and **append its scalar columns directly to `df_features.iloc[-1]`** (the final row that specialists and the King read). This requires zero changes to the `safe_predict()` or `get_all_predictions_safe()` interfaces — every specialist and the King automatically sees the enriched row.
- **D-03:** The candle context block must include ALL of the following explicit scalar features:
  - `candle_gap_pct` — `(current_close - prev_close) / prev_close` — momentum/gap signal
  - `candle_body_pct` — `abs(current_close - current_open) / current_open` — conviction of the current candle
  - `candle_direction` — `+1` if current candle is green (close > open), `-1` if red
  - `prev_candle_direction` — direction of the previous candle (+1 / -1)
  - `prev_latent_regime` — the HMM regime integer from the previous candle
  - `prev_transition_prob` — regime transition probability from the previous candle
- **D-04:** Keep the SSL latent embeddings (`ssl_0`…`ssl_63/127`) **and also** inject the explicit HMM regime scalars (`latent_regime`, `regime_transition_prob`) directly into the enriched row. Belt-and-suspenders: SSL handles implicit latent context, explicit scalars give the King a direct, clean handle on regime uncertainty. Do NOT rely on SSL embeddings alone to carry regime signal.

### C. Specialist Confidence Weighting
- **D-05:** Do NOT apply any external reweighting to specialist soft-preds before they enter the meta-row. Meta-King was trained on the combined OOF outputs of all specialists and has already learned the optimal internal weighting. Trust it completely.

### D. Parallel Specialist Inference
- **D-06:** Replace the sequential `for name, mtuple in council.models.items()` loop in `get_all_predictions_safe()` with a `concurrent.futures.ThreadPoolExecutor(max_workers=6)` fan-out. Use `max_workers=6` — 10 specialists on CPU with the GIL means 6 workers balances parallelism against thread contention (PyTorch releases the GIL for tensor ops so deep models benefit most). Collect futures with `as_completed()`. Failures are caught per-future and imputed as neutral `[0.33, 0.34, 0.33]` — the existing resilience contract is preserved.

### Latency Target
- **D-07:** Total time from candle-close detection to order-placed must be < 5 seconds on CPU. With ThreadPool inference (~1s) + multi-fold King averaging (~60ms) + order placement (~500ms Bybit API round-trip), this is achievable. Log per-candle latency to console with `time.perf_counter()`.

### Legacy Script Disposition
- **D-08:** `execute_joint.py` (RL/Dreamer execution), `signal_to_order.py` (legacy simple order layer), and `paper_trade.py` (early stub) are **retired from the active execution path**. The canonical production runner is `bybit_paper_runner.py` only. Do NOT re-implement their logic; reference them only for historical context if needed.

### Agent's Discretion
- Exact ThreadPool shutdown handling on `KeyboardInterrupt` (graceful `.shutdown(wait=False)`)
- Console log formatting for the per-candle timing breakdown
- Handling of `SOLUSDT` vs `BTCUSDT` King fold sets (both are on disk — agent decides whether to support multi-symbol in Phase 13 or only BTCUSDT as Phase 11's primary symbol)

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Core Execution Loop
- `Neuronova/execution/bybit_paper_runner.py` — Canonical main loop; the primary file being hardened in this phase. Read entire file before touching anything.
- `Neuronova/execution/specialist_council.py` — SpecialistCouncil class; must be updated to load all 4 King folds and expose `meta_king_folds: list` instead of `meta_king`.
- `Neuronova/execution/live_features.py` — `build_live_feature_row()` and `get_all_predictions_safe()`; ThreadPool refactor lives here.
- `Neuronova/execution/circuit_breaker.py` — Thread-safe CircuitBreaker; already production-ready, do not modify.

### Exit & Sizing Logic
- `Neuronova/backtest/backtest_trailing_manager.py` — `TrailingExitManager`, `compute_tpsl()`, `rr_gate()`; exit oracle. Do NOT change exit logic — walk-forward validated.
- `Neuronova/backtest/full_architecture_backtest.py` — `kelly_position_size()`; sizing function to import as-is.

### Feature Engineering
- `Neuronova/features/feature_engineering.py` — `build_all_features()`; the offline pipeline replicated statelessly every candle.
- `Neuronova/features/generate_232_mtf_features.py` — Reference for the full MTF feature set specialists are trained on.

### Model Architecture
- `Neuronova/models/ssl_encoder.py` — `load_ssl_encoder()` and `SSLTransformerEncoder`; SSL embedding generation for the feature row.

### Logging
- `Neuronova/utils/paper_trade_logger.py` — 14-field CSV trade logger; must write every closed trade.

### Prior Phase Decisions (carried forward)
- `.planning/phases/12-live-feature-extraction-pipeline/12-CONTEXT.md` — CPU loading, stateless rebuild, neutral imputation rules (D-01 through D-03 from Phase 12).
- `.planning/phases/11-paper-trading-with-bybit-account/11-CONTEXT.md` — REST polling, Bybit demo mode, 14-field log schema, circuit breaker thresholds.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `SpecialistCouncil.__init__()`: Already loads SSL encoder, classical ML, deep learning, and Darwin models. Needs `meta_king_folds` list added alongside existing `meta_king` (or replace). Single-fold King at `king_fold_0.pkl` is the current state.
- `safe_predict()` in `live_features.py`: Handles xgb/joblib/torch model types uniformly. Keep interface unchanged; wrap the caller loop in ThreadPool only.
- `get_all_predictions_safe()`: The fan-out aggregator. This is where ThreadPool replaces the sequential loop.
- `TrailingExitManager.check_exit()`: Implements 6 exit conditions (TP, SL, trailing-stop at 50% TP, regime-flip, 32h time-stop, signal-flip). Already wired into `bybit_paper_runner.py` — do not modify.
- `CircuitBreaker`: Thread-safe via `threading.Lock()`. Already production-ready.
- `wait_for_candle_close()`: Returns the closed OHLCV list `[ts, open, high, low, close, volume]`. Currently returns ONLY the last closed candle — needs to return **two** candles (prev + current) to support the candle context block.

### Established Patterns
- King folds on disk: `Neuronova/models/trained/Assets/{symbol}/15m/Meta King/meta_king/king_fold_{0..3}.pkl` — 4 folds for both BTCUSDT and SOLUSDT.
- All 10 specialists loaded at startup; map format is `council.models: dict[str, tuple[str, model]]` where first element is `"xgb"`, `"joblib"`, or `"torch"`.
- Soft-pred column naming: `{model_name}_prob_down`, `{model_name}_prob_neutral`, `{model_name}_prob_up` — must match Meta-King training column order exactly.

### Integration Points
- `wait_for_candle_close()` → must return `(prev_candle, current_candle)` tuple, not just `closed_candle`.
- Candle context block → enriched into `df_features` after `build_live_feature_row()` returns, before `get_all_predictions_safe()` is called.
- After ThreadPool fan-out → `meta_row` built as before, but `predict_proba()` called on all 4 `meta_king_folds`, averaged.
- Order placement → unchanged: `place_demo_order()` on Bybit demo private exchange.

</code_context>

<specifics>
## Specific Ideas

- **Multi-fold averaging formula:** `avg_probs = np.mean([fold.predict_proba(X_live)[0] for fold in council.meta_king_folds], axis=0)` — where `X_live` is the aligned `meta_row` DataFrame already constructed.
- **Candle context enrichment timing:** Fetch `limit=3` candles from `wait_for_candle_close()` (index 2 = current closed, index 1 = previous closed, index 0 = still forming). Build the context block from indices 1 and 2, then call `build_live_feature_row()`.
- **ThreadPool max_workers=6** is the recommended setting. If all 10 specialists are classical ML (no GIL release), reduce to 4. Log the actual specialist count at startup.
- **Per-candle timing log format:** `⏱ Inference | features={t1:.0f}ms | specialists={t2:.0f}ms | king={t3:.0f}ms | total={total:.0f}ms`
- User's north star: "maximum power I can from my models." Every edge available should be extracted: all 4 King folds, all 10 specialists in parallel, full candle context with explicit regime scalars, SSL embeddings. No shortcuts.

</specifics>

<deferred>
## Deferred Ideas

- **Online specialist performance tracking** — weighting specialists by their live accuracy. Explicitly decided NOT to do this (Meta-King handles weighting internally). Could be a future Phase 14 enhancement if live performance diverges significantly.
- **Multi-symbol parallel execution** (running BTCUSDT and SOLUSDT simultaneously in separate threads). Both King fold sets exist on disk. Deferred — Phase 13 focuses on single-symbol production hardening first.
- **WebSocket feed** instead of REST polling for sub-second candle detection. Deferred — REST with 10s buffer is stable and sufficient for 15m cadence.

</deferred>

---

*Phase: 13-Low-Latency Inference & Execution Engine*
*Context gathered: 2026-05-30*
