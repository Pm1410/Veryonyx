# Neuronova v2 — Post-Audit Rebuild

## What This Is

Neuronova is an autonomous crypto trading system built for Bybit perpetual futures. It runs on local hardware (RTX 4060) using a hierarchical ensemble of ML models to generate directional signals on 6 symbols: BTC, ETH, SOL, AVAX, BNB, DOGE on 15-minute timeframes. The system includes a full pipeline from data ingestion → feature engineering → model training → backtesting → live execution.

## Core Value

Achieve **consistent, friction-surviving positive returns** with verified OOF directional accuracy >52% on all traded symbols, validated through honest backtesting that matches the training label definition exactly.

## Post-Audit Reality Check (2026-07-11)

A deep forensic audit revealed the entire v1 pipeline is structurally broken:

- **All models predict at 45-47% directional accuracy** — worse than a coin flip (50%)
- **The backtester requires 83%+ win rate** to break even due to asymmetric R:R (1% TP / 4.5% SL)
- **Labels don't match trading parameters** — trained on symmetric 0.7% ATR barriers, traded with asymmetric 1%/4.5%
- **Embargo leakage** — submodel CV uses 20-bar embargo but labels look forward 32 bars
- **Dead models in ensemble** — Dreamer (100% neutral), HMM Regime (wrong schema), Darwin (too short)
- **18-month recency cutoff was abandoned** — models train on stale 5-year regimes

The full audit is at: `brain/28d311c1.../neuronova_deep_audit.md`

## Requirements

### Validated

- ✓ **Data Pipeline**: OHLCV ingestion, 232 MTF features, HMM regime detection — existing
- ✓ **Execution Engine**: Bybit paper/live runner, Telegram bot, circuit breaker — existing
- ✓ **Backtesting Framework**: backtest_king.py with friction modeling — existing (needs calibration)

### Active

- [ ] **SIGNAL-01**: All submodels must achieve >52% OOF directional accuracy on truly held-out data before entering the ensemble
- [ ] **SIGNAL-02**: Redesign labeling to use aligned barriers — the label definition must exactly match the trading execution parameters (same TP, SL, horizon)
- [ ] **SIGNAL-03**: Fix embargo in all submodel CV splits to be >= label horizon (32 bars minimum)
- [ ] **SIGNAL-04**: Prune dead models (Dreamer, HMM Regime wrong-schema, Darwin too-short) from the Meta-King input
- [ ] **SIGNAL-05**: Add non-price alpha sources (funding rate, liquidation cascades, OI flow, whale tracking)
- [ ] **BACKTEST-01**: Symmetric R:R backtesting — TP and SL must be symmetric (1:1) or TP-favoring (2:1+) to require achievable win rates (~55%)
- [ ] **BACKTEST-02**: Backtest friction must be verified against actual Bybit execution logs
- [ ] **META-01**: Meta-King must outperform its best submodel on OOF data, not just aggregate noise
- [ ] **META-02**: Remove autoregressive lag features that exploit label autocorrelation without forward edge
- [ ] **REGIME-01**: Reinstate 18-month recency cutoff or implement proper regime-adaptive training windows

### Out of Scope

- Cloud-based training — Must run strictly on local hardware (RTX 4060 8GB VRAM)
- Paid APIs — Rely entirely on free data (Binance/Bybit REST)
- HFT/sub-second strategies — 15-minute candle timeframe is the minimum granularity
- Multi-exchange arbitrage — Single exchange (Bybit) only

## Context

- **Hardware Budget**: Strict 8GB VRAM limit. Models must use gradient checkpointing, mixed precision, and sequence training to avoid OOM.
- **Market Reality**: 15-minute crypto directional prediction on liquid pairs is extremely hard. Market is dominated by HFT with sub-ms execution. Edge must come from (a) better features, (b) longer horizons, or (c) non-price signals.
- **Current State**: Infrastructure is solid (data pipeline, execution engine, Telegram bot). The signal generation layer (models + labels) is the broken component.
- **Prior v1 Milestone**: 22 phases completed but built on incorrect performance metrics. State metrics ("4.46 PF") were artifacts of look-ahead bias and embargo leakage.

## Constraints

- **Hardware**: Maximum 8GB VRAM during training (RTX 4060). Only one GPU model trained at a time.
- **Cost**: $0 operational budget for APIs or compute.
- **Speed**: Inference ensemble must produce a consensus signal in under 1 second.
- **Honesty**: No metric is trusted unless computed on truly held-out data with embargo >= label horizon.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Archive v1 planning, restart from audit | v1 metrics were artifacts of bias, not real edge | — Pending |
| Signal-first rebuild | No amount of execution optimization can fix sub-random predictions | — Pending |
| Mandatory >52% OOF directional accuracy gate | Below coin flip = negative expected value after friction | — Pending |
| Label-backtest alignment | Trained on one task, traded on another = structural failure | — Pending |
| Embargo >= label horizon | 20-bar embargo with 32-bar labels = target leakage | — Pending |
| Symmetric or TP-favoring R:R | Asymmetric SL (4.5%) with tiny TP (1%) requires 83% WR — unachievable | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-07-11 after deep forensic audit and v2 reinitialization*
