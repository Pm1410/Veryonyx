# Diagnostic Report — DOGEUSDT

> **Generated:** 2026-07-12 10:32:55  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| bb_width_1h | ✅ 0.0237 |
| hour_sin_4h | ✅ 0.0228 |
| adx_4h | ✅ 0.0220 |
| lag_return_5_4h | ✅ 0.0220 |
| hour_sin_1h | ✅ 0.0217 |
| hour_cos | ✅ 0.0212 |
| lag_return_1_4h | ✅ 0.0192 |
| adx_1h | ✅ 0.0183 |
| volume_4h | ✅ 0.0180 |
| corr_10_BNBUSDT | ✅ 0.0171 |
| day_cos_4h | ✅ 0.0170 |
| hour_sin | ✅ 0.0168 |
| mfi_14_1h | ✅ 0.0165 |
| day_cos | ✅ 0.0163 |
| day_cos_1h | ✅ 0.0163 |
| hour_cos_1h | ✅ 0.0161 |
| day_cos_1d | ✅ 0.0156 |
| rolling_volatility_rank | ✅ 0.0154 |
| wick_ratio | ✅ 0.0152 |
| bb_width_4h | ✅ 0.0152 |

✅ Max feature-target correlation = 0.0237 (threshold: 0.3)

### 1.2 Timestamp Continuity

- Total bars: **201,113**
- Date range: **2020-09-27 01:45:00** → **2026-06-23 23:15:00**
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
| Bars 0–5000 | 0.674 | 0.035 | 0.291 | — |
| Bars 5000–10000 | 0.623 | 0.022 | 0.354 | — |
| Bars 10000–15000 | 0.681 | 0.025 | 0.294 | — |
| Bars 15000–20000 | 0.641 | 0.025 | 0.334 | — |
| Bars 20000–25000 | 0.666 | 0.022 | 0.313 | — |
| Bars 25000–30000 | 0.677 | 0.011 | 0.312 | — |
| Bars 30000–35000 | 0.663 | 0.015 | 0.323 | — |
| Bars 35000–40000 | 0.652 | 0.017 | 0.331 | — |
| Bars 40000–45000 | 0.682 | 0.025 | 0.292 | — |
| Bars 45000–50000 | 0.642 | 0.028 | 0.330 | — |
| Bars 50000–55000 | 0.660 | 0.021 | 0.319 | — |
| Bars 55000–60000 | 0.686 | 0.026 | 0.288 | — |
| Bars 60000–65000 | 0.641 | 0.011 | 0.348 | — |
| Bars 65000–70000 | 0.658 | 0.014 | 0.328 | — |
| Bars 70000–75000 | 0.657 | 0.015 | 0.328 | — |
| Bars 75000–80000 | 0.658 | 0.018 | 0.324 | — |
| Bars 80000–85000 | 0.654 | 0.024 | 0.322 | — |
| Bars 85000–90000 | 0.689 | 0.039 | 0.272 | — |
| Bars 90000–95000 | 0.695 | 0.028 | 0.277 | — |
| Bars 95000–100000 | 0.682 | 0.026 | 0.292 | — |
| Bars 100000–105000 | 0.678 | 0.032 | 0.290 | — |
| Bars 105000–110000 | 0.624 | 0.030 | 0.346 | — |
| Bars 110000–115000 | 0.648 | 0.022 | 0.330 | — |
| Bars 115000–120000 | 0.670 | 0.023 | 0.307 | — |
| Bars 120000–125000 | 0.663 | 0.007 | 0.330 | — |
| Bars 125000–130000 | 0.694 | 0.019 | 0.288 | — |
| Bars 130000–135000 | 0.680 | 0.018 | 0.302 | — |
| Bars 135000–140000 | 0.656 | 0.018 | 0.325 | — |
| Bars 140000–145000 | 0.638 | 0.013 | 0.349 | — |
| Bars 145000–150000 | 0.679 | 0.012 | 0.309 | — |
| Bars 150000–155000 | 0.672 | 0.020 | 0.308 | — |
| Bars 155000–160000 | 0.654 | 0.015 | 0.331 | — |
| Bars 160000–165000 | 0.654 | 0.008 | 0.338 | — |
| Bars 165000–170000 | 0.676 | 0.017 | 0.308 | — |
| Bars 170000–175000 | 0.659 | 0.012 | 0.329 | — |
| Bars 175000–180000 | 0.696 | 0.023 | 0.282 | — |
| Bars 180000–185000 | 0.647 | 0.029 | 0.324 | — |
| Bars 185000–190000 | 0.712 | 0.034 | 0.254 | — |
| Bars 190000–195000 | 0.664 | 0.014 | 0.322 | — |
| Bars 195000–200000 | 0.677 | 0.009 | 0.314 | — |

✅ Max class drift from first to last window = 0.026 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.1721 | 0.2330 | 🚨 |
| lstm_ssl_ensemble_oof | 0.1205 | 0.3803 | 🚨 |
| tabnet_ensemble_oof | 0.3177 | 0.3188 | 🚨 |
| lgbm_ensemble_oof | 0.1639 | 0.2252 | 🚨 |
| augmentedode_transformer_oof | 0.2635 | 0.2616 | 🚨 |
| darwin_0_oof | 0.0130 | 0.3355 | 🚨 |
| catboost_oof | 0.1943 | 0.2422 | 🚨 |
| node_ensemble_oof | 0.0905 | 0.2408 | 🚨 |
| transformer_ssl_adv_oof | 0.0475 | 0.3036 | 🚨 |
| tcn_ssl_ensemble_oof | 0.1462 | 0.3594 | 🚨 |
| dreamer_oof | 0.0288 | 0.3822 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.490 | 0.472 | 0.662 | 0.512 | 0.323 | 0.354 | ✅ |
| lstm_ssl_ensemble_oof | 0.283 | 0.375 | 0.459 | 0.388 | 0.220 | 0.292 | ✅ |
| tabnet_ensemble_oof | 0.323 | 0.641 | 0.586 | 0.537 | 0.165 | 0.335 | ✅ |
| lgbm_ensemble_oof | 0.482 | 0.526 | 0.578 | 0.514 | 0.352 | 0.359 | ✅ |
| augmentedode_transformer_oof | 0.416 | 0.501 | 0.535 | 0.572 | 0.318 | 0.335 | ✅ |
| darwin_0_oof | 0.016 | 0.012 | 0.025 | 0.015 | 0.010 | 0.010 | ✅ |
| catboost_oof | 0.405 | 0.484 | 0.569 | 0.480 | 0.321 | 0.350 | ✅ |
| node_ensemble_oof | 0.450 | 0.479 | 0.546 | 0.499 | 0.343 | 0.372 | ✅ |
| transformer_ssl_adv_oof | 0.319 | 0.533 | 0.662 | 0.677 | 0.161 | 0.269 | ✅ |
| tcn_ssl_ensemble_oof | 0.422 | 0.389 | 0.440 | 0.318 | 0.301 | 0.256 | 🚨 |
| dreamer_oof | 0.023 | 0.022 | 0.019 | 0.018 | 0.015 | 0.012 | ✅ |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.4% | 0.027 | 🚨 |
| lstm_ssl_ensemble_oof | 19.5% | 0.298 | ✅ |
| tabnet_ensemble_oof | 0.7% | 0.021 | 🚨 |
| lgbm_ensemble_oof | 0.8% | 0.071 | 🚨 |
| augmentedode_transformer_oof | 7.8% | 0.179 | ✅ |
| darwin_0_oof | 100.0% | 1.000 | ✅ |
| catboost_oof | 11.1% | 0.415 | ✅ |
| node_ensemble_oof | 4.1% | 0.223 | 🚨 |
| transformer_ssl_adv_oof | 0.0% | 0.000 | 🚨 |
| tcn_ssl_ensemble_oof | 21.5% | 0.350 | ✅ |
| dreamer_oof | 100.0% | 1.000 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0306 | 0.0375 | 0.4588 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0540 | 0.0635 | 0.4000 | 🚨 |
| tabnet_ensemble_oof | 0.0341 | 0.0543 | 0.4595 | 🚨 |
| lgbm_ensemble_oof | 0.0707 | 0.0790 | 0.4890 | ✅ |
| augmentedode_transformer_oof | 0.0265 | 0.0391 | 0.3736 | 🚨 |
| darwin_0_oof | 0.0003 | 0.0001 | 0.3396 | 🚨 |
| catboost_oof | 0.0939 | 0.0996 | 0.4752 | ✅ |
| node_ensemble_oof | 0.0590 | 0.0769 | 0.4554 | ✅ |
| transformer_ssl_adv_oof | 0.0058 | 0.0091 | 0.3650 | 🚨 |
| tcn_ssl_ensemble_oof | 0.1311 | 0.1359 | 0.5177 | ✅ |
| dreamer_oof | 0.0091 | 0.0179 | 0.4378 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | 0.067 | 0.177 | 0.266 | 0.129 | -0.131 | 0.33 | 0.244 | 0.312 | 0.116 | -0.146 |
| lstm_ssl_ensemble_oof | 0.067 | — | 0.047 | 0.132 | 0.05 | -0.015 | 0.158 | 0.168 | 0.271 | 0.048 | -0.023 |
| tabnet_ensemble_oof | 0.177 | 0.047 | — | 0.14 | 0.247 | -0.144 | 0.205 | 0.154 | 0.394 | 0.058 | -0.144 |
| lgbm_ensemble_oof | 0.266 | 0.132 | 0.14 | — | 0.102 | -0.122 | 0.344 | 0.376 | 0.273 | 0.066 | -0.132 |
| augmentedode_transformer_oof | 0.129 | 0.05 | 0.247 | 0.102 | — | -0.145 | 0.111 | 0.166 | 0.241 | 0.054 | -0.093 |
| darwin_0_oof | -0.131 | -0.015 | -0.144 | -0.122 | -0.145 | — | -0.006 | -0.06 | -0.187 | -0.011 | 🚨1.0 |
| catboost_oof | 0.33 | 0.158 | 0.205 | 0.344 | 0.111 | -0.006 | — | 0.302 | 0.414 | 0.114 | -0.02 |
| node_ensemble_oof | 0.244 | 0.168 | 0.154 | 0.376 | 0.166 | -0.06 | 0.302 | — | 0.276 | 0.086 | -0.079 |
| transformer_ssl_adv_oof | 0.312 | 0.271 | 0.394 | 0.273 | 0.241 | -0.187 | 0.414 | 0.276 | — | -0.019 | -0.156 |
| tcn_ssl_ensemble_oof | 0.116 | 0.048 | 0.058 | 0.066 | 0.054 | -0.011 | 0.114 | 0.086 | -0.019 | — | -0.011 |
| dreamer_oof | -0.146 | -0.023 | -0.144 | -0.132 | -0.093 | 🚨1.0 | -0.02 | -0.079 | -0.156 | -0.011 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 4056 | ✅ |
| lstm_ssl_ensemble_oof | 2253 | ✅ |
| tabnet_ensemble_oof | 3218 | ✅ |
| lgbm_ensemble_oof | 2240 | ✅ |
| augmentedode_transformer_oof | 2784 | ✅ |
| darwin_0_oof | 0 | ⚠️ |
| catboost_oof | 917 | ✅ |
| node_ensemble_oof | 1727 | ✅ |
| transformer_ssl_adv_oof | 698 | ✅ |
| tcn_ssl_ensemble_oof | 1036 | ✅ |
| dreamer_oof | 1822 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 77.6% | 38840 |
| >0.5 | 33.4% | 16727 |
| >0.55 | 5.1% | 2567 |
| >0.6 | 0.2% | 86 |
| >0.65 | 0.0% | 0 |
| >0.7 | 0.0% | 0 |

✅ 5.1% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.193 | 0.309 | 1.000 | 15490 |
| 0.343 | 0.312 | 0.941 | 14581 |
| 0.373 | 0.311 | 0.872 | 13503 |
| 0.390 | 0.311 | 0.805 | 12474 |
| 0.403 | 0.312 | 0.741 | 11477 |
| 0.414 | 0.315 | 0.679 | 10515 |
| 0.424 | 0.315 | 0.610 | 9455 |
| 0.432 | 0.314 | 0.541 | 8381 |
| 0.441 | 0.312 | 0.471 | 7300 |
| 0.448 | 0.312 | 0.404 | 6251 |
| 0.456 | 0.311 | 0.336 | 5198 |
| 0.466 | 0.308 | 0.266 | 4122 |
| 0.476 | 0.299 | 0.194 | 2999 |
| 0.490 | 0.297 | 0.128 | 1987 |
| 0.510 | 0.295 | 0.064 | 985 |

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.256 | 0.673 | 1.000 | 33684 ⭐|
| 0.350 | 0.674 | 0.935 | 31498 ⭐|
| 0.375 | 0.676 | 0.871 | 29342 ⭐|
| 0.395 | 0.676 | 0.804 | 27075 ⭐|
| 0.412 | 0.674 | 0.735 | 24763 ⭐|
| 0.427 | 0.673 | 0.667 | 22482 ⭐|
| 0.440 | 0.673 | 0.601 | 20230 ⭐|
| 0.453 | 0.673 | 0.534 | 17984 ⭐|
| 0.465 | 0.675 | 0.468 | 15779 ⭐|
| 0.475 | 0.675 | 0.402 | 13537 ⭐|
| 0.485 | 0.678 | 0.336 | 11317 ⭐|
| 0.496 | 0.680 | 0.270 | 9086 ⭐|
| 0.506 | 0.683 | 0.203 | 6842 ⭐|
| 0.519 | 0.674 | 0.134 | 4505 ⭐|
| 0.537 | 0.664 | 0.066 | 2216 ⭐|

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.296 | -0.408 | 4742 | 🚨 |
| 0.52 | 0.294 | -0.411 | 2344 | 🚨 |
| 0.55 | 0.288 | -0.423 | 669 | 🚨 |
| 0.58 | 0.202 | -0.596 | 89 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **669**
- Win rate: **0.288**
- Total PnL (units): **-283.0**
- Max Drawdown (units): **-286.0**
- Sharpe proxy: **-0.466**

🚨 **RED FLAG**: Max drawdown = -286.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -0.466 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | 0.429 | 56 | 8348 | 🚨 |
| bear | 0.226 | 133 | 11752 | 🚨 |
| sideways | 0.290 | 480 | 29968 | 🚨 |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | 0.222 | 266 | 🚨 |
| mid_vol | 0.329 | 316 | 🚨 |
| high_vol | 0.345 | 87 | 🚨 |

---

_End of diagnostic report for DOGEUSDT. Generated at 2026-07-12 10:32:57_

