# Requirements: Neuronova v2

**Defined:** 2026-07-11
**Core Value:** Achieve consistent, friction-surviving positive returns with verified OOF directional accuracy >52% on all traded symbols.

## v2.0 Requirements

Requirements for the signal-rebuild milestone. Each maps to roadmap phases.

### Signal Quality (SIGNAL)

- [ ] **SIGNAL-01**: Redesign triple-barrier labeling so that the label barriers (TP, SL, horizon) exactly match the backtester's trading execution parameters
- [ ] **SIGNAL-02**: Achieve >52% OOF directional accuracy (Long/Short only, excluding Neutral) on every submodel across all 6 symbols on truly held-out data
- [ ] **SIGNAL-03**: Fix CV embargo in all submodel training scripts to be >= label horizon (minimum 32 bars for 32-bar labels, 150+ for Meta-King)
- [ ] **SIGNAL-04**: Prune ensemble — remove Dreamer (0% signal), HMM Regime (wrong column schema), Darwin (insufficient data coverage)
- [ ] **SIGNAL-05**: Add at least 2 non-price alpha features (funding rate, OI flow, liquidation cascades, or whale tracking) to the feature set
- [ ] **SIGNAL-06**: Implement a mandatory accuracy gate — no model enters the Meta-King ensemble unless it passes the >52% directional OOF threshold

### Backtesting (BACKTEST)

- [ ] **BACKTEST-01**: Use symmetric or TP-favoring R:R ratio (TP >= SL) so breakeven win rate is achievable (~55% max)
- [ ] **BACKTEST-02**: Validate backtest friction model against actual Bybit execution logs from live trading
- [ ] **BACKTEST-03**: Run walk-forward validation (train on window N, test on N+1, roll forward) instead of single-split OOF
- [ ] **BACKTEST-04**: Report all backtest metrics on the label-aligned horizon (not 120-bar when labels use 32-bar)

### Meta-Ensemble (META)

- [ ] **META-01**: Meta-King must outperform its best single submodel on truly held-out OOF data (otherwise it adds no value)
- [ ] **META-02**: Remove autoregressive lag features (consensus_pred_lag1..lag16) that exploit label autocorrelation rather than forward predictive edge
- [ ] **META-03**: Implement proper feature importance analysis to verify Meta-King learns from submodel *diversity*, not just averaging noise

### Regime Adaptation (REGIME)

- [ ] **REGIME-01**: Reinstate recency cutoff (18 months or adaptive) to prevent stale regime contamination
- [ ] **REGIME-02**: Implement walk-forward retraining windows instead of training on full history once

### Infrastructure (INFRA)

- [ ] **INFRA-01**: Unified diagnostic script that prints signal accuracy, label distribution, and backtest metrics in one run for all symbols
- [ ] **INFRA-02**: Model registry that tracks each submodel's OOF accuracy, last training date, and ensemble eligibility status

## v2.1 Requirements (Deferred)

### Advanced Alpha

- **ALPHA-01**: Incorporate cross-exchange funding rate spreads as features
- **ALPHA-02**: Integrate on-chain whale wallet movement tracking
- **ALPHA-03**: Implement sentiment analysis from crypto-specific social feeds (CT, Reddit)

### Execution Optimization

- **EXEC-01**: Smart order routing — split large orders across TWAP/VWAP
- **EXEC-02**: Dynamic position sizing based on Kelly criterion with verified edge

## Out of Scope

| Feature | Reason |
|---------|--------|
| Cloud training | $0 budget — must run on local RTX 4060 |
| Paid data APIs | $0 budget — free data only |
| Sub-minute timeframes | No HFT infrastructure; 15m is minimum granularity |
| Multi-exchange arbitrage | Single exchange (Bybit) reduces complexity |
| RL-based execution timing (Dreamer/Darwin) | Must fix signal first; execution layer is premature optimization |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| SIGNAL-01 | Phase 1 | Pending |
| SIGNAL-02 | Phase 2 | Pending |
| SIGNAL-03 | Phase 2 | Pending |
| SIGNAL-04 | Phase 2 | Pending |
| SIGNAL-05 | Phase 3 | Pending |
| SIGNAL-06 | Phase 2 | Pending |
| BACKTEST-01 | Phase 1 | Pending |
| BACKTEST-02 | Phase 4 | Pending |
| BACKTEST-03 | Phase 4 | Pending |
| BACKTEST-04 | Phase 1 | Pending |
| META-01 | Phase 5 | Pending |
| META-02 | Phase 5 | Pending |
| META-03 | Phase 5 | Pending |
| REGIME-01 | Phase 2 | Pending |
| REGIME-02 | Phase 4 | Pending |
| INFRA-01 | Phase 1 | Pending |
| INFRA-02 | Phase 5 | Pending |

**Coverage:**
- v2.0 requirements: 17 total
- Mapped to phases: 17
- Unmapped: 0 ✓

---
*Requirements defined: 2026-07-11*
*Last updated: 2026-07-11 after deep forensic audit*
