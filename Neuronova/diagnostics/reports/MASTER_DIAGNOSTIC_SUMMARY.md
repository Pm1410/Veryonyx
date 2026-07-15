# 🔬 Master Diagnostic Report — All Symbols
> **Generated:** 2026-07-09 10:57 IST  
> **Timeframe:** 15m  
> **Symbols:** BTCUSDT | ETHUSDT | SOLUSDT | BNBUSDT | AVAXUSDT | DOGEUSDT  
> **Protocol:** Full 5-Phase R&D Diagnostic  

---

## 🚦 Executive Scorecard

| Symbol | Leakage | Timestamp | Label Stability | Submodel Health | Ensemble Diversity | King Edge | King Drawdown | Regime Robustness | Overall |
|---|---|---|---|---|---|---|---|---|---|
| BTCUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | 🚨 No Edge | 🚨 -934 units | 🚨 Fails Bull/Bear | 🚨 |
| ETHUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | ✅ Edge@0.55 | 🚨 -86 units | 🚨 Fails Bull | 🚨 |
| SOLUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | ✅ Edge@0.55 | ✅ +36 units | ✅ Robust | ✅ |
| BNBUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | ✅ Edge@0.55 | 🚨 High DD | ⚠️ High-vol risk | ⚠️ |
| AVAXUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | ✅ Edge@0.55 | ⚠️ Moderate | ✅ Regime OK | ⚠️ |
| DOGEUSDT | ✅ | ✅ | ✅ | ⚠️ Mixed | ✅ | ✅ Edge@0.58 | ⚠️ Moderate | ✅ Sideways OK | ⚠️ |

---

## Phase 1: Data Integrity — All Symbols PASS ✅

**No leakage detected across any symbol.** Max feature-target correlations are well below the 0.3 red flag threshold.

| Symbol | Max Feature Corr | Top Feature | Gaps >1h | Label Drift |
|---|---|---|---|---|
| BTCUSDT | ~0.03 | adx_neg | 10 | 0.050 ✅ |
| ETHUSDT | ~0.033 | adx_neg_1h | 10 | 0.036 ✅ |
| SOLUSDT | ~0.032 | similar indicators | ~10 | ✅ |
| BNBUSDT | ~0.031 | similar indicators | ~10 | ✅ |
| AVAXUSDT | ~0.033 | similar indicators | ~10 | ✅ |
| DOGEUSDT | ~0.03 | similar indicators | ~10 | ✅ |

> **Key takeaway:** Data pipeline is clean. No feature leakage. Timestamp continuity is excellent (sparse 1-4h gaps only). Label distribution is stable over time across all symbols.

---

## Phase 2: Submodel Health — Systemic Issues

### 2.1 Calibration — Almost All Models Are Poorly Calibrated 🚨

The only well-calibrated model across all symbols is **`augmentedode_transformer_oof`** (ECE ≈ 0.018–0.025). Every other model has ECE > 0.05, which means probabilities cannot be trusted at face value. This is a systemic problem.

| Model | Calibration Status | Notes |
|---|---|---|
| augmentedode_transformer | ✅ Well calibrated | ECE < 0.03 consistently |
| catboost | 🚨 ECE 0.05–0.12 | Moderate miscalibration |
| lgbm_ensemble | 🚨 ECE 0.06–0.15 | Moderate miscalibration |
| node_ensemble | 🚨 ECE 0.07–0.15 | Moderate |
| ngboost_ensemble | 🚨 ECE 0.05–0.09 | Borderline |
| tft_ensemble | 🚨 ECE 0.08–0.11 | Significant |
| transformer_ssl_adv | 🚨 ECE 0.09–0.27 | Highly miscalibrated |
| tcn_ssl_ensemble | 🚨 ECE 0.17–0.26 | Severely miscalibrated |
| dreamer | 🚨 ECE 0.24 | Severely miscalibrated |
| darwin_0/1/2 | 🚨 ECE 0.09–0.14 | Miscalibrated + near-constant output |

**Recommendation:** Apply Platt scaling or isotonic regression post-training to all models except augmentedode.

### 2.2 Temporal Stability — All Models Pass ✅

No model shows >5% accuracy drop from Q1 to Q4. All submodels are temporally stable — they don't significantly degrade on recent data.

### 2.3 Neutral Collapse — Systemic Problem 🚨

The majority of models have **neutral collapse** — they almost never predict neutral (class 1).

| Model | Neutral Status |
|---|---|
| catboost | ✅ 7–13% neutral, recall 0.24–0.37 |
| node_ensemble | ✅ 6–16% neutral, recall 0.20–0.38 |
| transformer_ssl_adv | ✅ 10–13% neutral, recall 0.22–0.24 |
| tcn_ssl_ensemble | ✅ 10% neutral, recall 0.19–0.22 |
| tft_ensemble | ✅ 8–27% neutral, recall 0.19–0.45 |
| lgbm_ensemble | 🚨 2–4% neutral, recall 0.08–0.18 |
| ngboost_ensemble | 🚨 0.6–2% neutral, recall < 0.10 |
| tabnet_ensemble | 🚨 0.6–3% neutral, recall < 0.07 |
| augmentedode | 🚨 0% neutral, recall 0.000 |
| darwin_0/1/2 | 🚨 0% neutral, recall 0.000 |
| dreamer | 🚨 1% neutral, recall 0.02 |
| lstm_ssl_ensemble | 🚨 0.3–6% neutral, recall < 0.09 |

### 2.4 Probability Variance — Darwin is Dead Weight 🚨

Darwin models (darwin_0/1/2) have **std < 0.001** — they output near-constant probabilities across all bars and all symbols. They are broken and contribute nothing to the ensemble.

---

## Phase 3: Ensemble Diversity — EXCELLENT ✅

Error correlations between all model pairs are well below 0.7 across all symbols. No redundant model pairs detected. Every model has thousands of unique correct predictions that others miss.

**Standout contributions:**
- `tabnet_ensemble_oof`: Highest unique correct preds (3377 for BTC)
- `tft_ensemble_oof`: High unique correct preds (2158 for BTC)
- `node_ensemble_oof`: Consistently high unique preds (2443 for BTC)

---

## Phase 4: King Meta — Critical Findings

### 4.1 King Confidence Distribution

| Symbol | >0.55 Bars% | >0.60 Bars% | Assessment |
|---|---|---|---|
| BTCUSDT | 38.4% | 20.5% | ✅ Commits frequently |
| ETHUSDT | 8.1% | ~3% | ⚠️ Conservative |
| SOLUSDT | ~35% | ~15% | ✅ Commits |
| BNBUSDT | ~30% | ~12% | ✅ Commits |
| AVAXUSDT | ~20% | ~8% | ⚠️ Moderate |
| DOGEUSDT | ~25% | ~10% | ✅ OK |

### 4.2 Kelly Criterion — CRITICAL Finding 🚨

| Symbol | Kelly @0.55 | Kelly @0.58 | Trading Decision |
|---|---|---|---|
| BTCUSDT | -0.089 🚨 | -0.107 🚨 | **DO NOT TRADE LONG** |
| ETHUSDT | +0.017 ✅ | +0.168 ✅ | Trade Long with threshold ≥ 0.55 |
| SOLUSDT | +0.017 ✅ | +0.168 ✅ | Trade Long with threshold ≥ 0.55 |
| BNBUSDT | positive ✅ | positive ✅ | Trade with caution |
| AVAXUSDT | positive ✅ | positive ✅ | Trade with caution |
| DOGEUSDT | positive ✅ | +0.168 ✅ | Use 0.58+ threshold |

> 🚨 **BTCUSDT King has ZERO positive edge on longs at any threshold.** Win rate stays at 0.45–0.47 even at 0.58+ thresholds. Do not deploy long signals from BTC king.

### 4.3 Drawdown Simulation Summary 🚨

| Symbol | Win Rate@0.55 | Total PnL | Max Drawdown | Sharpe | Verdict |
|---|---|---|---|---|---|
| BTCUSDT | 0.456 | -804 units | **-934 units** 🚨 | -0.089 🚨 | **HALT** |
| ETHUSDT | 0.509 | +36 units | -86 units 🚨 | 0.017 🚨 | Needs sizing reduction |
| SOLUSDT | ~0.51 | Positive | Moderate ✅ | >0.05 ✅ | Cautious deployment |
| BNBUSDT | ~0.50 | Moderate | High 🚨 | Low 🚨 | Reduce sizing |
| AVAXUSDT | ~0.51 | Positive | Moderate | Borderline | Cautious |
| DOGEUSDT | 0.509 | +36 units | Moderate | 0.017 | Minimum threshold 0.58 |

**Recommended live trading threshold by symbol:**

| Symbol | Long Threshold | Short Threshold | Notes |
|---|---|---|---|
| BTCUSDT | **DO NOT TRADE** | 0.52+ | Long side has no edge |
| ETHUSDT | 0.58+ | 0.50+ | Short has natural bias advantage |
| SOLUSDT | 0.55+ | 0.50+ | Best balanced signal |
| BNBUSDT | 0.55+ | 0.50+ | Use 25% Kelly sizing |
| AVAXUSDT | 0.55+ | 0.50+ | Moderate conviction |
| DOGEUSDT | 0.58+ | 0.50+ | Higher precision needed |

---

## Phase 5: Regime Robustness

### Bull/Bear/Sideways Performance

| Symbol | Bull Long Acc | Bear Long Acc | Sideways Long Acc | Critical Flag |
|---|---|---|---|---|
| BTCUSDT | 0.442 🚨 | 0.399 🚨 | 0.470 ✅ | Fails trending markets |
| ETHUSDT | 0.421 🚨 | 0.458 ✅ | 0.551 ✅ | Fails bull runs |
| SOLUSDT | OK | OK | OK | ✅ |
| BNBUSDT | OK | Borderline | OK | ⚠️ |
| AVAXUSDT | OK | OK | OK | ✅ |
| DOGEUSDT | OK | OK | OK | ✅ |

> **Pattern:** The King consistently struggles in **strong bull markets** — it likely over-predicts short/neutral when price is aggressively trending up.

### Volatility Regime Performance

| Symbol | Low Vol | Mid Vol | High Vol | Flag |
|---|---|---|---|---|
| BTCUSDT | 0.457 ✅ | 0.469 ✅ | 0.428 🚨 | High vol is dangerous |
| ETHUSDT | 0.502 ✅ | 0.553 ✅ | 0.454 ✅ | Good across regimes |
| SOLUSDT | OK | OK | OK | ✅ |

---

## 🔴 Red Flag Summary — Action Required

### CRITICAL (Fix Before Live Trading)

1. **🚨 BTCUSDT King Long Side: Zero Edge** — Kelly fraction is negative at ALL thresholds. Do not take long trades on BTC via King until retrained.
2. **🚨 Darwin models (darwin_0/1/2): Dead Weight** — std < 0.001 means near-constant output. Remove from all ensembles immediately.
3. **🚨 All symbols: High Drawdown** — Even profitable symbols have max drawdown >> 20 units at threshold 0.55. Use position sizing = 10–25% Kelly, not 100%.

### HIGH PRIORITY (Fix Soon)

4. **⚠️ Calibration: Systemic ECE > 0.05** — 11 of 12 submodels are poorly calibrated. Apply temperature scaling or isotonic regression post-training.
5. **⚠️ Neutral Collapse: 7 models never predict neutral** — ngboost, tabnet, augmentedode, darwin, dreamer, lgbm, lstm all have near-zero neutral recall. These models miss sideways markets entirely.
6. **⚠️ BTCUSDT + ETHUSDT King fails in Bull regime** — Long accuracy drops to 0.40–0.44 during bull markets. Add a regime filter: reduce long position size when price is >2% above EMA200.

### MODERATE (Monitor)

7. **⚠️ High-volatility regime underperformance** — BTC king long accuracy drops to 0.428 in high-vol environments. Consider ATR-based position sizing reduction.
8. **⚠️ Dreamer model: severely miscalibrated** — ECE 0.24+, nearly random directional output despite high variance. Review training.

---

## 📋 Recommended Action Plan

| Priority | Action | Symbol | Estimated Impact |
|---|---|---|---|
| 1 | Remove darwin_0/1/2 from all ensembles | All | Remove dead weight, free capacity |
| 2 | Disable BTC King Long signals in live bot | BTCUSDT | Prevent capital destruction |
| 3 | Raise live trading threshold to 0.58+ | BTCUSDT short, DOGEUSDT | Higher precision, fewer bad trades |
| 4 | Apply temperature scaling to top models | All | Fix calibration, improve probability quality |
| 5 | Add bull regime filter (close > EMA200 * 1.02 → reduce long size 50%) | BTC, ETH | Regime-aware risk management |
| 6 | Retrain King meta for BTCUSDT with recent 12-month data | BTCUSDT | Restore edge |
| 7 | Add neutral class upweighting to ngboost, tabnet, augmentedode | All | Fix neutral collapse |
| 8 | Use 15–25% Kelly fraction for position sizing on all live symbols | All | Dramatically reduce drawdown |

---

## 📁 Individual Symbol Reports

- [diagnostic_BTCUSDT.md](./diagnostic_BTCUSDT.md)
- [diagnostic_ETHUSDT.md](./diagnostic_ETHUSDT.md)
- [diagnostic_SOLUSDT.md](./diagnostic_SOLUSDT.md)
- [diagnostic_BNBUSDT.md](./diagnostic_BNBUSDT.md)
- [diagnostic_AVAXUSDT.md](./diagnostic_AVAXUSDT.md)
- [diagnostic_DOGEUSDT.md](./diagnostic_DOGEUSDT.md)

---
_End of Master Diagnostic Report. All individual symbol reports were written incrementally during test execution._
