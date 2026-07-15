# Diagnostic Report — AVAXUSDT

> **Generated:** 2026-07-12 10:32:53  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| hour_cos | ✅ 0.0214 |
| zscore_50_1h | ✅ 0.0212 |
| hour_sin_4h | ✅ 0.0211 |
| adx_neg_1h | ✅ 0.0209 |
| hour_cos_1h | ✅ 0.0207 |
| zscore_20_1h | ✅ 0.0197 |
| bb_percent_1h | ✅ 0.0197 |
| rsi_14_1h | ✅ 0.0182 |
| zscore_20_4h | ✅ 0.0169 |
| bb_percent_4h | ✅ 0.0169 |
| mfi_14_1h | ✅ 0.0169 |
| stoch_k_4h | ✅ 0.0167 |
| funding_rate_rolling_std_8h | ✅ 0.0162 |
| stoch_k_1h | ✅ 0.0161 |
| stoch_d_1h | ✅ 0.0160 |
| funding_rate_rolling_std_24h | ✅ 0.0157 |
| adx_pos_1h | ✅ 0.0154 |
| wick_ratio | ✅ 0.0150 |
| macd_signal_1d | ✅ 0.0150 |
| zscore_50_4h | ✅ 0.0149 |

✅ Max feature-target correlation = 0.0214 (threshold: 0.3)

### 1.2 Timestamp Continuity

- Total bars: **182,426**
- Date range: **2021-04-10 02:15:00** → **2026-06-23 23:15:00**
- Large gaps (>1h): **5**
  - Gap `0 days 04:45:00` occurred 2x
  - Gap `0 days 02:45:00` occurred 1x
  - Gap `0 days 02:15:00` occurred 1x
  - Gap `0 days 01:30:00` occurred 1x

✅ Found 5 gaps >1h (red flag if >4h gaps exist frequently)

### 1.3 Label Distribution Stability

| Window | Short(0) | Neutral(1) | Long(2) | Drift Flag |
|---|---|---|---|---|
| Bars 0–5000 | 0.683 | 0.012 | 0.304 | — |
| Bars 5000–10000 | 0.675 | 0.006 | 0.319 | — |
| Bars 10000–15000 | 0.630 | 0.010 | 0.360 | — |
| Bars 15000–20000 | 0.677 | 0.008 | 0.315 | — |
| Bars 20000–25000 | 0.681 | 0.008 | 0.311 | — |
| Bars 25000–30000 | 0.644 | 0.014 | 0.341 | — |
| Bars 30000–35000 | 0.682 | 0.007 | 0.311 | — |
| Bars 35000–40000 | 0.688 | 0.010 | 0.302 | — |
| Bars 40000–45000 | 0.648 | 0.006 | 0.346 | — |
| Bars 45000–50000 | 0.666 | 0.011 | 0.323 | — |
| Bars 50000–55000 | 0.675 | 0.007 | 0.318 | — |
| Bars 55000–60000 | 0.674 | 0.018 | 0.308 | — |
| Bars 60000–65000 | 0.651 | 0.030 | 0.319 | — |
| Bars 65000–70000 | 0.673 | 0.022 | 0.305 | — |
| Bars 70000–75000 | 0.700 | 0.016 | 0.284 | — |
| Bars 75000–80000 | 0.676 | 0.026 | 0.299 | — |
| Bars 80000–85000 | 0.701 | 0.041 | 0.258 | — |
| Bars 85000–90000 | 0.637 | 0.016 | 0.347 | — |
| Bars 90000–95000 | 0.628 | 0.006 | 0.366 | — |
| Bars 95000–100000 | 0.676 | 0.020 | 0.304 | — |
| Bars 100000–105000 | 0.666 | 0.017 | 0.317 | — |
| Bars 105000–110000 | 0.696 | 0.008 | 0.296 | — |
| Bars 110000–115000 | 0.687 | 0.014 | 0.299 | — |
| Bars 115000–120000 | 0.674 | 0.012 | 0.314 | — |
| Bars 120000–125000 | 0.671 | 0.014 | 0.315 | — |
| Bars 125000–130000 | 0.635 | 0.013 | 0.352 | — |
| Bars 130000–135000 | 0.675 | 0.010 | 0.315 | — |
| Bars 135000–140000 | 0.669 | 0.017 | 0.314 | — |
| Bars 140000–145000 | 0.673 | 0.005 | 0.322 | — |
| Bars 145000–150000 | 0.653 | 0.014 | 0.333 | — |
| Bars 150000–155000 | 0.652 | 0.009 | 0.340 | — |
| Bars 155000–160000 | 0.682 | 0.026 | 0.293 | — |
| Bars 160000–165000 | 0.672 | 0.037 | 0.290 | — |
| Bars 165000–170000 | 0.665 | 0.030 | 0.305 | — |
| Bars 170000–175000 | 0.680 | 0.023 | 0.297 | — |
| Bars 175000–180000 | 0.686 | 0.012 | 0.302 | — |

✅ Max class drift from first to last window = 0.003 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.2678 | 0.2258 | 🚨 |
| lstm_ssl_ensemble_oof | 0.1700 | 0.3877 | 🚨 |
| tabnet_ensemble_oof | 0.1908 | 0.4107 | 🚨 |
| lgbm_ensemble_oof | 0.1497 | 0.1878 | 🚨 |
| augmentedode_transformer_oof | 0.0945 | 0.2659 | 🚨 |
| darwin_0_oof | 0.0317 | 0.3467 | 🚨 |
| catboost_oof | 0.1420 | 0.2344 | 🚨 |
| node_ensemble_oof | 0.1038 | 0.2753 | 🚨 |
| transformer_ssl_adv_oof | 0.0718 | 0.2804 | 🚨 |
| tcn_ssl_ensemble_oof | 0.1719 | 0.3091 | 🚨 |
| dreamer_oof | 0.0096 | 0.3415 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.509 | 0.507 | 0.664 | 0.503 | 0.326 | 0.320 | ✅ |
| lstm_ssl_ensemble_oof | 0.449 | 0.489 | 0.536 | 0.490 | 0.314 | 0.350 | ✅ |
| tabnet_ensemble_oof | 0.445 | 0.633 | 0.578 | 0.542 | 0.306 | 0.368 | ✅ |
| lgbm_ensemble_oof | 0.546 | 0.566 | 0.570 | 0.447 | 0.353 | 0.298 | 🚨 |
| augmentedode_transformer_oof | 0.348 | 0.437 | 0.499 | 0.672 | 0.216 | 0.268 | ✅ |
| darwin_0_oof | 0.326 | 0.329 | 0.308 | 0.290 | 0.164 | 0.150 | ✅ |
| catboost_oof | 0.472 | 0.467 | 0.526 | 0.378 | 0.357 | 0.312 | 🚨 |
| node_ensemble_oof | 0.453 | 0.570 | 0.531 | 0.422 | 0.337 | 0.338 | ✅ |
| transformer_ssl_adv_oof | 0.673 | 0.671 | 0.666 | 0.672 | 0.268 | 0.268 | ✅ |
| tcn_ssl_ensemble_oof | 0.595 | 0.501 | 0.449 | 0.509 | 0.332 | 0.339 | 🚨 |
| dreamer_oof | 0.009 | 0.020 | 0.012 | 0.020 | 0.006 | 0.013 | ✅ |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.0% | 0.000 | 🚨 |
| lstm_ssl_ensemble_oof | 7.4% | 0.171 | ✅ |
| tabnet_ensemble_oof | 1.8% | 0.106 | 🚨 |
| lgbm_ensemble_oof | 0.1% | 0.012 | 🚨 |
| augmentedode_transformer_oof | 0.0% | 0.000 | 🚨 |
| darwin_0_oof | 0.0% | 0.000 | 🚨 |
| catboost_oof | 9.1% | 0.337 | ✅ |
| node_ensemble_oof | 4.6% | 0.222 | 🚨 |
| transformer_ssl_adv_oof | 0.0% | 0.000 | 🚨 |
| tcn_ssl_ensemble_oof | 6.1% | 0.117 | 🚨 |
| dreamer_oof | 100.0% | 0.999 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0316 | 0.0318 | 0.4710 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0782 | 0.0616 | 0.4383 | 🚨 |
| tabnet_ensemble_oof | 0.0393 | 0.0468 | 0.4554 | 🚨 |
| lgbm_ensemble_oof | 0.0502 | 0.0563 | 0.4825 | ✅ |
| augmentedode_transformer_oof | 0.0271 | 0.0256 | 0.3966 | 🚨 |
| darwin_0_oof | 0.0002 | 0.0002 | 0.3449 | 🚨 |
| catboost_oof | 0.0683 | 0.0782 | 0.4573 | ✅ |
| node_ensemble_oof | 0.0626 | 0.0716 | 0.4608 | ✅ |
| transformer_ssl_adv_oof | 0.0077 | 0.0055 | 0.3903 | 🚨 |
| tcn_ssl_ensemble_oof | 0.0885 | 0.1010 | 0.5206 | ✅ |
| dreamer_oof | 0.0059 | 0.0008 | 0.3472 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | 0.153 | 0.154 | 0.289 | 0.05 | -0.404 | 0.365 | 0.168 | 0.323 | 0.185 | -0.143 |
| lstm_ssl_ensemble_oof | 0.153 | — | 0.085 | 0.059 | 0.013 | -0.167 | 0.115 | 0.071 | 0.161 | 0.067 | -0.086 |
| tabnet_ensemble_oof | 0.154 | 0.085 | — | 0.147 | 0.072 | -0.361 | 0.072 | 0.256 | 0.371 | 0.136 | -0.117 |
| lgbm_ensemble_oof | 0.289 | 0.059 | 0.147 | — | -0.127 | -0.111 | 0.205 | 0.304 | 0.238 | 0.147 | -0.14 |
| augmentedode_transformer_oof | 0.05 | 0.013 | 0.072 | -0.127 | — | -0.604 | -0.027 | -0.07 | 0.015 | 0.024 | -0.131 |
| darwin_0_oof | -0.404 | -0.167 | -0.361 | -0.111 | -0.604 | — | -0.061 | -0.083 | -0.961 | -0.204 | -0.09 |
| catboost_oof | 0.365 | 0.115 | 0.072 | 0.205 | -0.027 | -0.061 | — | 0.182 | 0.022 | 0.102 | -0.033 |
| node_ensemble_oof | 0.168 | 0.071 | 0.256 | 0.304 | -0.07 | -0.083 | 0.182 | — | 0.158 | 0.107 | -0.073 |
| transformer_ssl_adv_oof | 0.323 | 0.161 | 0.371 | 0.238 | 0.015 | -0.961 | 0.022 | 0.158 | — | 0.231 | -0.191 |
| tcn_ssl_ensemble_oof | 0.185 | 0.067 | 0.136 | 0.147 | 0.024 | -0.204 | 0.102 | 0.107 | 0.231 | — | -0.106 |
| dreamer_oof | -0.143 | -0.086 | -0.117 | -0.14 | -0.131 | -0.09 | -0.033 | -0.073 | -0.191 | -0.106 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 868 | ✅ |
| lstm_ssl_ensemble_oof | 210 | ✅ |
| tabnet_ensemble_oof | 934 | ✅ |
| lgbm_ensemble_oof | 3769 | ✅ |
| augmentedode_transformer_oof | 2215 | ✅ |
| darwin_0_oof | 884 | ✅ |
| catboost_oof | 328 | ✅ |
| node_ensemble_oof | 2232 | ✅ |
| transformer_ssl_adv_oof | 1783 | ✅ |
| tcn_ssl_ensemble_oof | 0 | ⚠️ |
| dreamer_oof | 1730 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 62.2% | 31137 |
| >0.5 | 10.9% | 5472 |
| >0.55 | 0.7% | 371 |
| >0.6 | 0.0% | 12 |
| >0.65 | 0.0% | 0 |
| >0.7 | 0.0% | 0 |

🚨 **RED FLAG**: 0.7% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.220 | 0.310 | 1.000 | 15507 |
| 0.377 | 0.313 | 0.942 | 14607 |
| 0.394 | 0.313 | 0.876 | 13582 |
| 0.406 | 0.312 | 0.806 | 12499 |
| 0.414 | 0.313 | 0.739 | 11465 |
| 0.422 | 0.313 | 0.674 | 10450 |
| 0.428 | 0.314 | 0.608 | 9434 |
| 0.434 | 0.314 | 0.540 | 8376 |
| 0.440 | 0.315 | 0.473 | 7339 |
| 0.445 | 0.314 | 0.405 | 6284 |
| 0.451 | 0.313 | 0.337 | 5222 |
| 0.457 | 0.314 | 0.270 | 4189 |
| 0.464 | 0.313 | 0.202 | 3127 |
| 0.473 | 0.308 | 0.132 | 2054 |
| 0.489 | 0.295 | 0.063 | 984 |
| 0.586 | 0.300 | 0.000 | 3 |

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.194 | 0.672 | 1.000 | 33627 ⭐|
| 0.376 | 0.673 | 0.936 | 31464 ⭐|
| 0.396 | 0.673 | 0.868 | 29202 ⭐|
| 0.407 | 0.672 | 0.801 | 26919 ⭐|
| 0.416 | 0.673 | 0.735 | 24704 ⭐|
| 0.424 | 0.673 | 0.668 | 22456 ⭐|
| 0.431 | 0.672 | 0.600 | 20175 ⭐|
| 0.437 | 0.672 | 0.533 | 17928 ⭐|
| 0.443 | 0.670 | 0.465 | 15647 ⭐|
| 0.449 | 0.672 | 0.400 | 13444 ⭐|
| 0.455 | 0.671 | 0.333 | 11185 ⭐|
| 0.463 | 0.666 | 0.264 | 8885 ⭐|
| 0.472 | 0.659 | 0.196 | 6605 ⭐|
| 0.483 | 0.654 | 0.130 | 4364 ⭐|
| 0.501 | 0.638 | 0.063 | 2130 ⭐|
| 0.602 | 0.100 | 0.000 | 1 |

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.284 | -0.433 | 2017 | 🚨 |
| 0.52 | 0.316 | -0.368 | 804 | 🚨 |
| 0.55 | 0.395 | -0.211 | 147 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **147**
- Win rate: **0.395**
- Total PnL (units): **-31.0**
- Max Drawdown (units): **-33.0**
- Sharpe proxy: **-0.215**

🚨 **RED FLAG**: Max drawdown = -33.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -0.215 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | — | 13 | 9002 | ⚠️ too few |
| bear | — | 10 | 12603 | ⚠️ too few |
| sideways | 0.403 | 124 | 28463 | 🚨 |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | 0.429 | 119 | 🚨 |
| mid_vol | 0.259 | 27 | 🚨 |
| high_vol | — | 1 | ⚠️ too few |

---

_End of diagnostic report for AVAXUSDT. Generated at 2026-07-12 10:32:55_

