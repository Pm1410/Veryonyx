# Roadmap: Neuronova v2.0 — Signal Rebuild

**Created:** 2026-07-11
**Milestone:** v2.0 — Signal-First Rebuild
**Phases:** 7
**Estimated:** 5-7 sessions

> This roadmap is sequenced by **dependency order**. Signal quality (Phase 1-2) must be fixed before anything downstream matters. The infrastructure exists — the problem is entirely in the signal generation layer.

---

## Phase 1: Label-Backtest Alignment & Diagnostic Infrastructure
**Goal:** Fix the fundamental mismatch between what models are trained to predict and how trades are executed. Build a single diagnostic script that exposes signal quality across all symbols.

**Requirements:** SIGNAL-01, BACKTEST-01, BACKTEST-04, INFRA-01

**Deliverables:**
- [ ] Redesigned `label_all_features.py` — barriers must match backtest execution parameters exactly (same TP%, SL%, horizon)
- [ ] Choose one of: (a) symmetric TP/SL (1:1 R:R), or (b) TP-favoring asymmetric (e.g. 2% TP / 1% SL)
- [ ] Update `backtest_king.py` default constants to match the new label definition
- [ ] Create `diagnostics/signal_quality_report.py` — prints OOF accuracy, label distribution, confusion matrix, and directional precision for every model × symbol in one run
- [ ] Re-run labeling pipeline on all 6 symbols with new parameters
- [ ] Verify label distribution is still reasonable (25-40% each class)

**UAT:**
- Label barrier widths == backtest TP/SL
- Label horizon == backtest hold period
- Breakeven win rate <= 55% (computed from R:R)
- Diagnostic script runs end-to-end and produces a clear pass/fail per model

---

## Phase 2: Submodel CV Fix & Ensemble Pruning
**Goal:** Fix embargo leakage in all submodel training scripts and remove dead models from the ensemble.

**Requirements:** SIGNAL-02, SIGNAL-03, SIGNAL-04, SIGNAL-06, REGIME-01

**Deliverables:**
- [ ] Update `get_purged_cv_splits()` in all training scripts — `embargo >= label_horizon` (32+ bars)
- [ ] Remove Dreamer from Meta-King input list (100% neutral = zero signal)
- [ ] Remove HMM Regime from Meta-King input (wrong column schema — `regime_prob_*` != `prob_*`)
- [ ] Remove Darwin from Meta-King input (60k rows truncates the entire ensemble via inner join)
- [ ] Reinstate 18-month recency cutoff in all submodel training scripts
- [ ] Retrain all remaining submodels (LGBM, CatBoost, NGBoost, TabNet, NODE, LSTM, Transformer, TCN, NeuralODE) with fixed embargo and recency cutoff
- [ ] Implement accuracy gate: submodel must achieve >52% directional OOF accuracy to be saved to `soft_preds/`
- [ ] Run diagnostic script from Phase 1 — all retained models must pass the >52% gate

**UAT:**
- All submodel training scripts have embargo >= 32
- Dreamer, HMM Regime, Darwin removed from Meta-King's `required_models` list
- All retained models show >52% directional OOF accuracy in diagnostic output
- Recency cutoff active (verified by checking training data date range in logs)

---

## Phase 3: Non-Price Feature Engineering
**Goal:** Add alpha sources that price-only features can't provide — giving models genuine information advantage.

**Requirements:** SIGNAL-05

**Deliverables:**
- [ ] Add **funding rate** as a feature (Bybit REST API, free) — current rate + 8h/24h rolling average
- [ ] Add **open interest delta** as a feature — OI changes signal institutional positioning shifts
- [ ] Add **liquidation cascade indicators** — large liquidation events often precede mean-reversion
- [ ] Integrate new features into `feature_engineering.py` and `indicators.py`
- [ ] Re-run labeling and feature generation pipeline on all 6 symbols
- [ ] Verify that new features have >0.01 mutual information with the target

**UAT:**
- Feature count increased by at least 6 new non-price columns
- MI analysis shows new features contribute measurable information
- No NaN contamination from new feature joins

---

## Phase 4: Walk-Forward Validation & Backtest Calibration
**Goal:** Replace single-split OOF with honest walk-forward validation. Calibrate friction model against real execution.

**Requirements:** BACKTEST-02, BACKTEST-03, REGIME-02

**Deliverables:**
- [ ] Implement walk-forward CV: train on rolling 12-month window, test on next 3 months, roll forward
- [ ] Compare walk-forward results to single-split OOF — flag any model where single-split inflates accuracy by >3%
- [ ] Compare backtest friction (slippage, fees) against actual Bybit execution logs from the live trading sessions
- [ ] Adjust friction parameters if backtest is overly pessimistic or optimistic vs reality
- [ ] Generate a "reality-adjusted" backtest on the full dataset with calibrated friction

**UAT:**
- Walk-forward results available for all 6 symbols
- Friction parameters documented and justified against real execution data
- No model shows >3% accuracy gap between single-split and walk-forward

---

## Phase 5: Meta-King Rebuild
**Goal:** Rebuild the Meta-King ensemble using only validated, edge-positive submodels with clean features.

**Requirements:** META-01, META-02, META-03, INFRA-02

**Deliverables:**
- [ ] Remove all autoregressive lag features (`consensus_pred_lag*`, `consensus_agreement_*`)
- [ ] Train Meta-King only on submodels that passed the >52% accuracy gate
- [ ] Verify Meta-King OOF accuracy > best single submodel (otherwise ensemble adds no value)
- [ ] Feature importance analysis — verify Meta-King is learning from submodel *diversity*, not just averaging
- [ ] Create model registry tracking: model name, OOF accuracy, last trained date, ensemble eligible (yes/no)
- [ ] Run full backtest with aligned labels and calibrated friction — target: positive returns over 12+ months

**UAT:**
- Meta-King directional accuracy > best submodel accuracy
- No autoregressive lag features in Meta-King feature set
- Model registry file exists and is up-to-date
- Backtest shows positive returns on at least 3 out of 6 symbols

---

## Phase 6: Full Honest Backtest & Performance Report
**Goal:** Run the definitive backtest on all 6 symbols using the rebuilt pipeline, with honest metrics.

**Deliverables:**
- [ ] Full dataset backtest for all 6 symbols with aligned labels and calibrated friction
- [ ] Walk-forward backtest for all 6 symbols
- [ ] Cross-symbol correlation matrix (prediction diversity analysis)
- [ ] Generate comprehensive report with: equity curves, Sharpe, Sortino, Max DD, trade counts, win rates
- [ ] Compare v2 results to v1 audit baseline — quantify improvement

**UAT:**
- All 6 symbols have backtest results
- At least 4 out of 6 symbols show positive returns
- No metric uses look-ahead bias or insufficient embargo

---

## Phase 7: Live Deployment & Monitoring
**Goal:** Deploy the rebuilt pipeline to production and monitor real-world performance.

**Deliverables:**
- [ ] Update execution engine (`bybit_paper_runner.py`) to use aligned TP/SL parameters
- [ ] Deploy retrained models to server
- [ ] Run paper trading for 2 weeks and compare to backtest predictions
- [ ] Set up daily Telegram report showing: actual vs predicted accuracy, PnL, trade count
- [ ] If paper trading confirms edge: switch to live with minimum position sizes

**UAT:**
- Paper trading running for 2+ weeks
- Actual directional accuracy within 3% of OOF prediction
- No model degradation (accuracy stays above 52% threshold)

---

## Progress

| Phase | Status | Started | Completed |
|-------|--------|---------|-----------|
| 1 | Completed | 2026-07-11 | 2026-07-11 |
| 2 | Completed | 2026-07-11 | 2026-07-11 |
| 3 | Completed | 2026-07-11 | 2026-07-11 |
| 4 | Completed | 2026-07-11 | 2026-07-11 |
| 5 | Completed | 2026-07-11 | 2026-07-11 |
| 6 | Pending | — | — |
| 7 | Pending | — | — |

---
*Roadmap created: 2026-07-11 after deep forensic audit*
*Last updated: 2026-07-11*
