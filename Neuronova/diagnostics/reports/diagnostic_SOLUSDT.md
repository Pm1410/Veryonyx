# Diagnostic Report — SOLUSDT

> **Generated:** 2026-07-12 10:32:48  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| lag_return_5_4h | ✅ 0.0192 |
| adx_neg_1h | ✅ 0.0175 |
| adx_pos | ✅ 0.0164 |
| macd_hist_1h | ✅ 0.0159 |
| zscore_50 | ✅ 0.0154 |
| lag_return_1_4h | ✅ 0.0143 |
| bb_percent_1h | ✅ 0.0134 |
| zscore_20_1h | ✅ 0.0134 |
| stoch_d_1h | ✅ 0.0133 |
| bb_upper_1h | ✅ 0.0130 |
| kc_lower_1h | ✅ 0.0128 |
| kc_middle_1h | ✅ 0.0128 |
| kc_upper_1h | ✅ 0.0128 |
| open_1d | ✅ 0.0126 |
| vwap_1h | ✅ 0.0126 |
| ema_26_1h | ✅ 0.0126 |
| bb_lower_1h | ✅ 0.0126 |
| ichi_b | ✅ 0.0125 |
| ema_50_1h | ✅ 0.0125 |
| ema_12_1h | ✅ 0.0125 |

✅ Max feature-target correlation = 0.0192 (threshold: 0.3)

### 1.2 Timestamp Continuity

- Total bars: **186,452**
- Date range: **2021-02-27 02:15:00** → **2026-06-23 23:15:00**
- Large gaps (>1h): **6**
  - Gap `0 days 04:45:00` occurred 2x
  - Gap `0 days 01:45:00` occurred 1x
  - Gap `0 days 02:45:00` occurred 1x
  - Gap `0 days 02:15:00` occurred 1x
  - Gap `0 days 01:30:00` occurred 1x

✅ Found 6 gaps >1h (red flag if >4h gaps exist frequently)

### 1.3 Label Distribution Stability

| Window | Short(0) | Neutral(1) | Long(2) | Drift Flag |
|---|---|---|---|---|
| Bars 0–5000 | 0.647 | 0.004 | 0.349 | — |
| Bars 5000–10000 | 0.685 | 0.009 | 0.306 | — |
| Bars 10000–15000 | 0.666 | 0.008 | 0.326 | — |
| Bars 15000–20000 | 0.654 | 0.009 | 0.337 | — |
| Bars 20000–25000 | 0.686 | 0.010 | 0.305 | — |
| Bars 25000–30000 | 0.701 | 0.007 | 0.292 | — |
| Bars 30000–35000 | 0.653 | 0.006 | 0.341 | — |
| Bars 35000–40000 | 0.646 | 0.009 | 0.345 | — |
| Bars 40000–45000 | 0.700 | 0.015 | 0.286 | — |
| Bars 45000–50000 | 0.670 | 0.003 | 0.327 | — |
| Bars 50000–55000 | 0.647 | 0.011 | 0.342 | — |
| Bars 55000–60000 | 0.690 | 0.015 | 0.295 | — |
| Bars 60000–65000 | 0.660 | 0.016 | 0.324 | — |
| Bars 65000–70000 | 0.661 | 0.023 | 0.317 | — |
| Bars 70000–75000 | 0.684 | 0.025 | 0.291 | — |
| Bars 75000–80000 | 0.666 | 0.026 | 0.307 | — |
| Bars 80000–85000 | 0.663 | 0.014 | 0.323 | — |
| Bars 85000–90000 | 0.672 | 0.025 | 0.302 | — |
| Bars 90000–95000 | 0.627 | 0.006 | 0.367 | — |
| Bars 95000–100000 | 0.641 | 0.009 | 0.350 | — |
| Bars 100000–105000 | 0.670 | 0.010 | 0.320 | — |
| Bars 105000–110000 | 0.645 | 0.007 | 0.348 | — |
| Bars 110000–115000 | 0.663 | 0.015 | 0.322 | — |
| Bars 115000–120000 | 0.677 | 0.018 | 0.304 | — |
| Bars 120000–125000 | 0.646 | 0.016 | 0.338 | — |
| Bars 125000–130000 | 0.648 | 0.013 | 0.338 | — |
| Bars 130000–135000 | 0.676 | 0.015 | 0.309 | — |
| Bars 135000–140000 | 0.676 | 0.007 | 0.318 | — |
| Bars 140000–145000 | 0.653 | 0.018 | 0.329 | — |
| Bars 145000–150000 | 0.647 | 0.008 | 0.345 | — |
| Bars 150000–155000 | 0.652 | 0.010 | 0.337 | — |
| Bars 155000–160000 | 0.644 | 0.017 | 0.339 | — |
| Bars 160000–165000 | 0.705 | 0.013 | 0.281 | — |
| Bars 165000–170000 | 0.659 | 0.029 | 0.312 | — |
| Bars 170000–175000 | 0.683 | 0.033 | 0.284 | — |
| Bars 175000–180000 | 0.668 | 0.016 | 0.316 | — |
| Bars 180000–185000 | 0.697 | 0.015 | 0.288 | — |

✅ Max class drift from first to last window = 0.061 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.1433 | 0.2319 | 🚨 |
| lstm_ssl_ensemble_oof | 0.2446 | 0.2079 | 🚨 |
| tabnet_ensemble_oof | 0.2483 | 0.3517 | 🚨 |
| lgbm_ensemble_oof | 0.2501 | 0.2303 | 🚨 |
| augmentedode_transformer_oof | 0.0909 | 0.2696 | 🚨 |
| darwin_0_oof | 0.0221 | 0.3371 | 🚨 |
| catboost_oof | 0.1179 | 0.2545 | 🚨 |
| node_ensemble_oof | 0.1833 | 0.2086 | 🚨 |
| transformer_ssl_adv_oof | 0.0652 | 0.2749 | 🚨 |
| tcn_ssl_ensemble_oof | 0.2379 | 0.2841 | 🚨 |
| dreamer_oof | 0.0201 | 0.3154 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.424 | 0.650 | 0.637 | 0.513 | 0.285 | 0.331 | ✅ |
| lstm_ssl_ensemble_oof | 0.381 | 0.412 | 0.560 | 0.597 | 0.251 | 0.341 | ✅ |
| tabnet_ensemble_oof | 0.633 | 0.613 | 0.602 | 0.334 | 0.311 | 0.199 | 🚨 |
| lgbm_ensemble_oof | 0.594 | 0.621 | 0.548 | 0.495 | 0.326 | 0.329 | 🚨 |
| augmentedode_transformer_oof | 0.320 | 0.511 | 0.586 | 0.467 | 0.192 | 0.331 | ✅ |
| darwin_0_oof | 0.322 | 0.340 | 0.307 | 0.298 | 0.162 | 0.153 | ✅ |
| catboost_oof | 0.508 | 0.479 | 0.505 | 0.452 | 0.333 | 0.350 | 🚨 |
| node_ensemble_oof | 0.543 | 0.596 | 0.554 | 0.481 | 0.355 | 0.333 | 🚨 |
| transformer_ssl_adv_oof | 0.666 | 0.658 | 0.554 | 0.308 | 0.267 | 0.157 | 🚨 |
| tcn_ssl_ensemble_oof | 0.506 | 0.449 | 0.518 | 0.461 | 0.334 | 0.324 | ✅ |
| dreamer_oof | 0.535 | 0.372 | 0.354 | 0.362 | 0.248 | 0.209 | 🚨 |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.0% | 0.003 | 🚨 |
| lstm_ssl_ensemble_oof | 9.9% | 0.198 | ✅ |
| tabnet_ensemble_oof | 0.0% | 0.000 | 🚨 |
| lgbm_ensemble_oof | 0.1% | 0.017 | 🚨 |
| augmentedode_transformer_oof | 5.8% | 0.157 | ✅ |
| darwin_0_oof | 0.0% | 0.000 | 🚨 |
| catboost_oof | 8.8% | 0.289 | ✅ |
| node_ensemble_oof | 1.6% | 0.084 | 🚨 |
| transformer_ssl_adv_oof | 0.0% | 0.000 | 🚨 |
| tcn_ssl_ensemble_oof | 9.9% | 0.184 | ✅ |
| dreamer_oof | 40.2% | 0.429 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0358 | 0.0324 | 0.4814 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0876 | 0.0822 | 0.4635 | ✅ |
| tabnet_ensemble_oof | 0.0218 | 0.0272 | 0.4648 | 🚨 |
| lgbm_ensemble_oof | 0.0484 | 0.0486 | 0.4808 | 🚨 |
| augmentedode_transformer_oof | 0.0501 | 0.0380 | 0.4043 | 🚨 |
| darwin_0_oof | 0.0007 | 0.0005 | 0.3387 | 🚨 |
| catboost_oof | 0.0672 | 0.0713 | 0.4542 | ✅ |
| node_ensemble_oof | 0.0558 | 0.0591 | 0.4652 | ✅ |
| transformer_ssl_adv_oof | 0.0048 | 0.0065 | 0.3904 | 🚨 |
| tcn_ssl_ensemble_oof | 0.1137 | 0.1076 | 0.5115 | ✅ |
| dreamer_oof | 0.0010 | 0.0015 | 0.3511 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | 0.212 | 0.247 | 0.376 | 0.253 | -0.334 | 0.256 | 0.319 | 0.274 | 0.126 | 0.184 |
| lstm_ssl_ensemble_oof | 0.212 | — | -0.155 | 0.028 | 0.403 | -0.686 | 0.152 | 0.053 | -0.247 | 0.12 | 0.106 |
| tabnet_ensemble_oof | 0.247 | -0.155 | — | 0.277 | -0.086 | 0.279 | 0.152 | 0.221 | 0.666 | -0.042 | 0.173 |
| lgbm_ensemble_oof | 0.376 | 0.028 | 0.277 | — | 0.051 | -0.104 | 0.223 | 0.447 | 0.369 | 0.127 | 0.201 |
| augmentedode_transformer_oof | 0.253 | 0.403 | -0.086 | 0.051 | — | -0.365 | 0.162 | 0.093 | -0.097 | 0.122 | -0.001 |
| darwin_0_oof | -0.334 | -0.686 | 0.279 | -0.104 | -0.365 | — | -0.121 | -0.089 | 0.526 | -0.136 | -0.51 |
| catboost_oof | 0.256 | 0.152 | 0.152 | 0.223 | 0.162 | -0.121 | — | 0.183 | 0.161 | 0.081 | 0.083 |
| node_ensemble_oof | 0.319 | 0.053 | 0.221 | 0.447 | 0.093 | -0.089 | 0.183 | — | 0.313 | 0.102 | 0.165 |
| transformer_ssl_adv_oof | 0.274 | -0.247 | 0.666 | 0.369 | -0.097 | 0.526 | 0.161 | 0.313 | — | 0.043 | 0.166 |
| tcn_ssl_ensemble_oof | 0.126 | 0.12 | -0.042 | 0.127 | 0.122 | -0.136 | 0.081 | 0.102 | 0.043 | — | 0.069 |
| dreamer_oof | 0.184 | 0.106 | 0.173 | 0.201 | -0.001 | -0.51 | 0.083 | 0.165 | 0.166 | 0.069 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 907 | ✅ |
| lstm_ssl_ensemble_oof | 1087 | ✅ |
| tabnet_ensemble_oof | 1278 | ✅ |
| lgbm_ensemble_oof | 1394 | ✅ |
| augmentedode_transformer_oof | 1355 | ✅ |
| darwin_0_oof | 1302 | ✅ |
| catboost_oof | 791 | ✅ |
| node_ensemble_oof | 1483 | ✅ |
| transformer_ssl_adv_oof | 84 | ✅ |
| tcn_ssl_ensemble_oof | 121 | ✅ |
| dreamer_oof | 19537 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 85.6% | 42834 |
| >0.5 | 33.5% | 16752 |
| >0.55 | 8.4% | 4219 |
| >0.6 | 2.3% | 1165 |
| >0.65 | 0.7% | 349 |
| >0.7 | 0.2% | 87 |

✅ 8.4% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.172 | 0.315 | 1.000 | 15759 |
| 0.368 | 0.316 | 0.939 | 14790 |
| 0.393 | 0.318 | 0.875 | 13790 |
| 0.409 | 0.317 | 0.807 | 12721 |
| 0.422 | 0.318 | 0.741 | 11684 |
| 0.433 | 0.317 | 0.672 | 10584 |
| 0.442 | 0.317 | 0.605 | 9534 |
| 0.451 | 0.316 | 0.536 | 8440 |
| 0.460 | 0.316 | 0.468 | 7370 |
| 0.468 | 0.316 | 0.401 | 6316 |
| 0.476 | 0.314 | 0.332 | 5236 |
| 0.485 | 0.315 | 0.266 | 4198 |
| 0.495 | 0.318 | 0.202 | 3182 |
| 0.507 | 0.319 | 0.135 | 2126 |
| 0.525 | 0.322 | 0.068 | 1076 |
| 0.730 | 0.000 | 0.000 | 0 |

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.170 | 0.668 | 1.000 | 33463 ⭐|
| 0.352 | 0.669 | 0.935 | 31292 ⭐|
| 0.386 | 0.669 | 0.867 | 29016 ⭐|
| 0.407 | 0.669 | 0.801 | 26799 ⭐|
| 0.423 | 0.669 | 0.734 | 24566 ⭐|
| 0.435 | 0.671 | 0.670 | 22404 ⭐|
| 0.444 | 0.671 | 0.603 | 20194 ⭐|
| 0.452 | 0.673 | 0.538 | 18001 ⭐|
| 0.459 | 0.674 | 0.471 | 15776 ⭐|
| 0.466 | 0.676 | 0.405 | 13554 ⭐|
| 0.473 | 0.678 | 0.338 | 11304 ⭐|
| 0.481 | 0.678 | 0.270 | 9037 ⭐|
| 0.493 | 0.678 | 0.203 | 6778 ⭐|
| 0.511 | 0.677 | 0.135 | 4511 ⭐|
| 0.545 | 0.689 | 0.069 | 2293 ⭐|
| 0.747 | 1.000 | 0.000 | 2 ⭐|

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.316 | -0.367 | 8347 | 🚨 |
| 0.52 | 0.323 | -0.353 | 4034 | 🚨 |
| 0.55 | 0.316 | -0.369 | 1179 | 🚨 |
| 0.58 | 0.369 | -0.263 | 407 | 🚨 |
| 0.6 | 0.353 | -0.295 | 207 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **1179**
- Win rate: **0.316**
- Total PnL (units): **-435.0**
- Max Drawdown (units): **-436.0**
- Sharpe proxy: **-0.397**

🚨 **RED FLAG**: Max drawdown = -436.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -0.397 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | 0.227 | 220 | 9439 | 🚨 |
| bear | 0.322 | 115 | 10985 | 🚨 |
| sideways | 0.338 | 844 | 29644 | 🚨 |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | 0.335 | 890 | 🚨 |
| mid_vol | 0.274 | 259 | 🚨 |
| high_vol | 0.100 | 30 | 🚨 |

---

_End of diagnostic report for SOLUSDT. Generated at 2026-07-12 10:32:50_

