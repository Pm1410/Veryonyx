# Diagnostic Report — ETHUSDT

> **Generated:** 2026-07-12 10:32:45  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| adx_neg_1h | ✅ 0.0242 |
| lag_return_1_4h | ✅ 0.0228 |
| adx_pos | ✅ 0.0199 |
| adx_neg | ✅ 0.0184 |
| funding_rate_rolling_std_8h | ✅ 0.0178 |
| volatility_metric | ✅ 0.0170 |
| zscore_50 | ✅ 0.0170 |
| adx | ✅ 0.0169 |
| bb_upper_4h | ✅ 0.0167 |
| high_1d | ✅ 0.0167 |
| bb_lower_1d | ✅ 0.0166 |
| close_1d | ✅ 0.0165 |
| atr_14 | ✅ 0.0165 |
| kc_upper_4h | ✅ 0.0164 |
| bb_upper_1h | ✅ 0.0164 |
| open_1d | ✅ 0.0164 |
| adx_neg_4h | ✅ 0.0164 |
| ema_50_4h | ✅ 0.0162 |
| ema_200_1h | ✅ 0.0162 |
| ema_26_4h | ✅ 0.0162 |

✅ Max feature-target correlation = 0.0242 (threshold: 0.3)

### 1.2 Timestamp Continuity

- Total bars: **203,980**
- Date range: **2020-08-28 05:00:00** → **2026-06-23 23:15:00**
- Large gaps (>1h): **10**
  - Gap `0 days 01:15:00` occurred 2x
  - Gap `0 days 01:30:00` occurred 2x
  - Gap `0 days 04:45:00` occurred 2x
  - Gap `0 days 04:15:00` occurred 1x
  - Gap `0 days 01:45:00` occurred 1x

✅ Found 10 gaps >1h (red flag if >4h gaps exist frequently)

### 1.3 Label Distribution Stability

| Window | Short(0) | Neutral(1) | Long(2) | Drift Flag |
|---|---|---|---|---|
| Bars 0–5000 | 0.665 | 0.010 | 0.326 | — |
| Bars 5000–10000 | 0.674 | 0.017 | 0.309 | — |
| Bars 10000–15000 | 0.645 | 0.012 | 0.343 | — |
| Bars 15000–20000 | 0.653 | 0.004 | 0.343 | — |
| Bars 20000–25000 | 0.652 | 0.011 | 0.337 | — |
| Bars 25000–30000 | 0.678 | 0.006 | 0.316 | — |
| Bars 30000–35000 | 0.655 | 0.010 | 0.334 | — |
| Bars 35000–40000 | 0.660 | 0.008 | 0.332 | — |
| Bars 40000–45000 | 0.666 | 0.013 | 0.322 | — |
| Bars 45000–50000 | 0.679 | 0.017 | 0.304 | — |
| Bars 50000–55000 | 0.656 | 0.015 | 0.329 | — |
| Bars 55000–60000 | 0.667 | 0.025 | 0.309 | — |
| Bars 60000–65000 | 0.682 | 0.012 | 0.306 | — |
| Bars 65000–70000 | 0.648 | 0.010 | 0.342 | — |
| Bars 70000–75000 | 0.670 | 0.016 | 0.314 | — |
| Bars 75000–80000 | 0.643 | 0.020 | 0.337 | — |
| Bars 80000–85000 | 0.613 | 0.072 | 0.314 | — |
| Bars 85000–90000 | 0.665 | 0.035 | 0.300 | — |
| Bars 90000–95000 | 0.651 | 0.031 | 0.318 | — |
| Bars 95000–100000 | 0.641 | 0.039 | 0.321 | — |
| Bars 100000–105000 | 0.542 | 0.207 | 0.250 | — |
| Bars 105000–110000 | 0.604 | 0.096 | 0.300 | — |
| Bars 110000–115000 | 0.621 | 0.017 | 0.363 | — |
| Bars 115000–120000 | 0.663 | 0.021 | 0.316 | — |
| Bars 120000–125000 | 0.616 | 0.011 | 0.374 | — |
| Bars 125000–130000 | 0.662 | 0.014 | 0.324 | — |
| Bars 130000–135000 | 0.675 | 0.022 | 0.303 | — |
| Bars 135000–140000 | 0.656 | 0.015 | 0.329 | — |
| Bars 140000–145000 | 0.650 | 0.020 | 0.330 | — |
| Bars 145000–150000 | 0.646 | 0.018 | 0.336 | — |
| Bars 150000–155000 | 0.681 | 0.012 | 0.307 | — |
| Bars 155000–160000 | 0.661 | 0.021 | 0.317 | — |
| Bars 160000–165000 | 0.630 | 0.017 | 0.353 | — |
| Bars 165000–170000 | 0.649 | 0.016 | 0.335 | — |
| Bars 170000–175000 | 0.649 | 0.008 | 0.343 | — |
| Bars 175000–180000 | 0.669 | 0.021 | 0.310 | — |
| Bars 180000–185000 | 0.664 | 0.021 | 0.315 | — |
| Bars 185000–190000 | 0.633 | 0.061 | 0.305 | — |
| Bars 190000–195000 | 0.666 | 0.028 | 0.305 | — |
| Bars 195000–200000 | 0.654 | 0.027 | 0.319 | — |

✅ Max class drift from first to last window = 0.018 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.0994 | 0.2242 | 🚨 |
| lstm_ssl_ensemble_oof | 0.1477 | 0.3553 | 🚨 |
| tabnet_ensemble_oof | 0.3838 | 0.2444 | 🚨 |
| lgbm_ensemble_oof | 0.1886 | 0.2206 | 🚨 |
| augmentedode_transformer_oof | 0.0974 | 0.4335 | 🚨 |
| darwin_0_oof | 0.0106 | 0.3312 | 🚨 |
| catboost_oof | 0.1163 | 0.2182 | 🚨 |
| node_ensemble_oof | 0.1232 | 0.2500 | 🚨 |
| transformer_ssl_adv_oof | 0.0625 | 0.2677 | 🚨 |
| tcn_ssl_ensemble_oof | 0.2785 | 0.2721 | 🚨 |
| dreamer_oof | 0.0771 | 0.4808 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.452 | 0.493 | 0.457 | 0.527 | 0.302 | 0.377 | ✅ |
| lstm_ssl_ensemble_oof | 0.413 | 0.421 | 0.398 | 0.365 | 0.306 | 0.301 | ✅ |
| tabnet_ensemble_oof | 0.406 | 0.371 | 0.454 | 0.628 | 0.270 | 0.302 | ✅ |
| lgbm_ensemble_oof | 0.549 | 0.482 | 0.487 | 0.498 | 0.348 | 0.380 | 🚨 |
| augmentedode_transformer_oof | 0.320 | 0.335 | 0.396 | 0.276 | 0.161 | 0.232 | ✅ |
| darwin_0_oof | 0.018 | 0.014 | 0.032 | 0.028 | 0.012 | 0.018 | ✅ |
| catboost_oof | 0.390 | 0.459 | 0.451 | 0.404 | 0.304 | 0.334 | ✅ |
| node_ensemble_oof | 0.561 | 0.478 | 0.505 | 0.455 | 0.357 | 0.360 | 🚨 |
| transformer_ssl_adv_oof | 0.319 | 0.513 | 0.658 | 0.660 | 0.161 | 0.265 | ✅ |
| tcn_ssl_ensemble_oof | 0.457 | 0.415 | 0.474 | 0.412 | 0.316 | 0.321 | ✅ |
| dreamer_oof | 0.011 | 0.029 | 0.042 | 0.024 | 0.007 | 0.016 | ✅ |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.9% | 0.038 | 🚨 |
| lstm_ssl_ensemble_oof | 20.9% | 0.377 | ✅ |
| tabnet_ensemble_oof | 0.9% | 0.028 | 🚨 |
| lgbm_ensemble_oof | 1.8% | 0.092 | 🚨 |
| augmentedode_transformer_oof | 14.6% | 0.296 | ✅ |
| darwin_0_oof | 100.0% | 1.000 | ✅ |
| catboost_oof | 16.2% | 0.526 | ✅ |
| node_ensemble_oof | 7.0% | 0.198 | ✅ |
| transformer_ssl_adv_oof | 0.0% | 0.000 | 🚨 |
| tcn_ssl_ensemble_oof | 15.6% | 0.300 | ✅ |
| dreamer_oof | 100.0% | 1.000 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0495 | 0.0438 | 0.4641 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0988 | 0.0926 | 0.4534 | ✅ |
| tabnet_ensemble_oof | 0.0514 | 0.0403 | 0.4653 | ✅ |
| lgbm_ensemble_oof | 0.0749 | 0.0792 | 0.4932 | ✅ |
| augmentedode_transformer_oof | 0.0563 | 0.0476 | 0.4075 | 🚨 |
| darwin_0_oof | 0.0010 | 0.0003 | 0.3435 | 🚨 |
| catboost_oof | 0.0878 | 0.0775 | 0.4564 | ✅ |
| node_ensemble_oof | 0.0732 | 0.0728 | 0.4519 | ✅ |
| transformer_ssl_adv_oof | 0.0107 | 0.0087 | 0.3825 | 🚨 |
| tcn_ssl_ensemble_oof | 0.1578 | 0.1594 | 0.5617 | ✅ |
| dreamer_oof | 0.0041 | 0.0177 | 0.4284 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | 0.069 | 0.13 | 0.207 | 0.021 | -0.118 | 0.178 | 0.148 | 0.173 | 0.047 | -0.157 |
| lstm_ssl_ensemble_oof | 0.069 | — | 0.021 | 0.03 | 0.128 | 0.079 | 0.165 | 0.085 | 0.149 | 0.047 | -0.008 |
| tabnet_ensemble_oof | 0.13 | 0.021 | — | 0.07 | 0.163 | -0.17 | 0.05 | 0.036 | 0.363 | -0.01 | -0.155 |
| lgbm_ensemble_oof | 0.207 | 0.03 | 0.07 | — | -0.082 | -0.09 | 0.145 | 0.373 | 0.021 | 0.05 | -0.147 |
| augmentedode_transformer_oof | 0.021 | 0.128 | 0.163 | -0.082 | — | 0.1 | 0.165 | -0.036 | 0.081 | 0.018 | -0.014 |
| darwin_0_oof | -0.118 | 0.079 | -0.17 | -0.09 | 0.1 | — | 0.056 | -0.005 | -0.212 | -0.043 | 🚨1.0 |
| catboost_oof | 0.178 | 0.165 | 0.05 | 0.145 | 0.165 | 0.056 | — | 0.151 | 0.162 | 0.105 | 0.036 |
| node_ensemble_oof | 0.148 | 0.085 | 0.036 | 0.373 | -0.036 | -0.005 | 0.151 | — | 0.058 | 0.08 | -0.107 |
| transformer_ssl_adv_oof | 0.173 | 0.149 | 0.363 | 0.021 | 0.081 | -0.212 | 0.162 | 0.058 | — | 0.05 | -0.194 |
| tcn_ssl_ensemble_oof | 0.047 | 0.047 | -0.01 | 0.05 | 0.018 | -0.043 | 0.105 | 0.08 | 0.05 | — | -0.043 |
| dreamer_oof | -0.157 | -0.008 | -0.155 | -0.147 | -0.014 | 🚨1.0 | 0.036 | -0.107 | -0.194 | -0.043 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 3649 | ✅ |
| lstm_ssl_ensemble_oof | 3382 | ✅ |
| tabnet_ensemble_oof | 2913 | ✅ |
| lgbm_ensemble_oof | 2340 | ✅ |
| augmentedode_transformer_oof | 1309 | ✅ |
| darwin_0_oof | 0 | ⚠️ |
| catboost_oof | 1464 | ✅ |
| node_ensemble_oof | 2367 | ✅ |
| transformer_ssl_adv_oof | 1236 | ✅ |
| tcn_ssl_ensemble_oof | 391 | ✅ |
| dreamer_oof | 1862 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 64.6% | 32366 |
| >0.5 | 29.2% | 14622 |
| >0.55 | 5.4% | 2696 |
| >0.6 | 0.7% | 344 |
| >0.65 | 0.0% | 17 |
| >0.7 | 0.0% | 0 |

✅ 5.4% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.187 | 0.318 | 1.000 | 15934 |
| 0.339 | 0.324 | 0.950 | 15144 |
| 0.364 | 0.327 | 0.890 | 14189 |
| 0.382 | 0.328 | 0.824 | 13131 |
| 0.395 | 0.328 | 0.755 | 12028 |
| 0.405 | 0.327 | 0.685 | 10908 |
| 0.413 | 0.326 | 0.614 | 9778 |
| 0.420 | 0.324 | 0.542 | 8644 |
| 0.427 | 0.324 | 0.475 | 7564 |
| 0.436 | 0.323 | 0.406 | 6462 |
| 0.444 | 0.322 | 0.337 | 5370 |
| 0.453 | 0.324 | 0.272 | 4329 |
| 0.464 | 0.326 | 0.205 | 3268 |
| 0.476 | 0.326 | 0.137 | 2176 |
| 0.494 | 0.327 | 0.068 | 1091 |

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.199 | 0.658 | 1.000 | 32924 ⭐|
| 0.345 | 0.658 | 0.933 | 30730 ⭐|
| 0.375 | 0.659 | 0.869 | 28601 ⭐|
| 0.394 | 0.661 | 0.805 | 26490 ⭐|
| 0.408 | 0.663 | 0.740 | 24355 ⭐|
| 0.420 | 0.666 | 0.675 | 22226 ⭐|
| 0.432 | 0.668 | 0.610 | 20072 ⭐|
| 0.443 | 0.670 | 0.543 | 17887 ⭐|
| 0.455 | 0.671 | 0.476 | 15674 ⭐|
| 0.468 | 0.672 | 0.408 | 13447 ⭐|
| 0.481 | 0.675 | 0.342 | 11268 ⭐|
| 0.494 | 0.677 | 0.274 | 9037 ⭐|
| 0.508 | 0.677 | 0.206 | 6782 ⭐|
| 0.523 | 0.677 | 0.137 | 4517 ⭐|
| 0.542 | 0.681 | 0.069 | 2273 ⭐|

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.317 | -0.367 | 2638 | 🚨 |
| 0.52 | 0.294 | -0.412 | 1030 | 🚨 |
| 0.55 | 0.255 | -0.491 | 212 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **212**
- Win rate: **0.255**
- Total PnL (units): **-104.0**
- Max Drawdown (units): **-104.0**
- Sharpe proxy: **-0.562**

🚨 **RED FLAG**: Max drawdown = -104.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -0.562 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | — | 17 | 7631 | ⚠️ too few |
| bear | 0.191 | 68 | 8988 | 🚨 |
| sideways | 0.315 | 127 | 33449 | 🚨 |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | 0.113 | 62 | 🚨 |
| mid_vol | 0.360 | 86 | 🚨 |
| high_vol | 0.250 | 64 | 🚨 |

---

_End of diagnostic report for ETHUSDT. Generated at 2026-07-12 10:32:48_

