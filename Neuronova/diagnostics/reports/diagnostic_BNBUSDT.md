# Diagnostic Report — BNBUSDT

> **Generated:** 2026-07-12 10:32:50  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| hour_cos_1h | ✅ 0.0274 |
| hour_cos | ✅ 0.0268 |
| hour_sin_4h | ✅ 0.0245 |
| corr_10_ETHUSDT | ✅ 0.0175 |
| corr_50_SOLUSDT | ✅ 0.0173 |
| corr_50_ETHUSDT | ✅ 0.0170 |
| corr_50_BTCUSDT | ✅ 0.0157 |
| corr_10_BTCUSDT | ✅ 0.0156 |
| corr_10_AVAXUSDT | ✅ 0.0149 |
| lag_return_1_4h | ✅ 0.0138 |
| corr_50_DOGEUSDT | ✅ 0.0132 |
| lag_return_5_4h | ✅ 0.0129 |
| corr_10_DOGEUSDT | ✅ 0.0129 |
| atr_14_1d | ✅ 0.0126 |
| corr_50_AVAXUSDT | ✅ 0.0119 |
| corr_10_SOLUSDT | ✅ 0.0118 |
| atr_14_4h | ✅ 0.0115 |
| macd_hist | ✅ 0.0115 |
| bid_ask_imbalance_proxy | ✅ 0.0112 |
| lag_return_3_4h | ✅ 0.0112 |

✅ Max feature-target correlation = 0.0274 (threshold: 0.3)

### 1.2 Timestamp Continuity

- Total bars: **201,788**
- Date range: **2020-09-20 01:00:00** → **2026-06-23 23:15:00**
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
| Bars 0–5000 | 0.655 | 0.014 | 0.330 | — |
| Bars 5000–10000 | 0.666 | 0.012 | 0.322 | — |
| Bars 10000–15000 | 0.617 | 0.015 | 0.367 | — |
| Bars 15000–20000 | 0.656 | 0.008 | 0.336 | — |
| Bars 20000–25000 | 0.691 | 0.008 | 0.301 | — |
| Bars 25000–30000 | 0.674 | 0.008 | 0.317 | — |
| Bars 30000–35000 | 0.672 | 0.012 | 0.316 | — |
| Bars 35000–40000 | 0.655 | 0.018 | 0.327 | — |
| Bars 40000–45000 | 0.677 | 0.013 | 0.310 | — |
| Bars 45000–50000 | 0.659 | 0.009 | 0.332 | — |
| Bars 50000–55000 | 0.667 | 0.010 | 0.323 | — |
| Bars 55000–60000 | 0.669 | 0.016 | 0.316 | — |
| Bars 60000–65000 | 0.660 | 0.008 | 0.333 | — |
| Bars 65000–70000 | 0.662 | 0.013 | 0.325 | — |
| Bars 70000–75000 | 0.658 | 0.020 | 0.323 | — |
| Bars 75000–80000 | 0.685 | 0.023 | 0.292 | — |
| Bars 80000–85000 | 0.633 | 0.020 | 0.347 | — |
| Bars 85000–90000 | 0.674 | 0.035 | 0.291 | — |
| Bars 90000–95000 | 0.684 | 0.032 | 0.284 | — |
| Bars 95000–100000 | 0.684 | 0.013 | 0.302 | — |
| Bars 100000–105000 | 0.657 | 0.034 | 0.309 | — |
| Bars 105000–110000 | 0.647 | 0.026 | 0.327 | — |
| Bars 110000–115000 | 0.663 | 0.018 | 0.319 | — |
| Bars 115000–120000 | 0.654 | 0.021 | 0.325 | — |
| Bars 120000–125000 | 0.643 | 0.016 | 0.341 | — |
| Bars 125000–130000 | 0.660 | 0.022 | 0.318 | — |
| Bars 130000–135000 | 0.678 | 0.017 | 0.305 | — |
| Bars 135000–140000 | 0.653 | 0.017 | 0.330 | — |
| Bars 140000–145000 | 0.659 | 0.017 | 0.324 | — |
| Bars 145000–150000 | 0.658 | 0.013 | 0.329 | — |
| Bars 150000–155000 | 0.682 | 0.015 | 0.303 | — |
| Bars 155000–160000 | 0.652 | 0.017 | 0.331 | — |
| Bars 160000–165000 | 0.664 | 0.006 | 0.331 | — |
| Bars 165000–170000 | 0.604 | 0.061 | 0.336 | — |
| Bars 170000–175000 | 0.642 | 0.014 | 0.345 | — |
| Bars 175000–180000 | 0.648 | 0.018 | 0.335 | — |
| Bars 180000–185000 | 0.665 | 0.027 | 0.308 | — |
| Bars 185000–190000 | 0.664 | 0.032 | 0.304 | — |
| Bars 190000–195000 | 0.665 | 0.015 | 0.320 | — |
| Bars 195000–200000 | 0.659 | 0.021 | 0.320 | — |

✅ Max class drift from first to last window = 0.011 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.1420 | 0.1847 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0647 | 0.2062 | 🚨 |
| tabnet_ensemble_oof | 0.3090 | 0.3278 | 🚨 |
| lgbm_ensemble_oof | 0.1238 | 0.1889 | 🚨 |
| augmentedode_transformer_oof | 0.0928 | 0.2644 | 🚨 |
| darwin_0_oof | 0.0148 | 0.3248 | 🚨 |
| catboost_oof | 0.1235 | 0.3189 | 🚨 |
| node_ensemble_oof | 0.1672 | 0.2987 | 🚨 |
| transformer_ssl_adv_oof | 0.0587 | 0.2738 | 🚨 |
| tcn_ssl_ensemble_oof | 0.2485 | 0.3598 | 🚨 |
| dreamer_oof | 0.0896 | 0.3182 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.439 | 0.525 | 0.663 | 0.648 | 0.295 | 0.264 | ✅ |
| lstm_ssl_ensemble_oof | 0.428 | 0.526 | 0.616 | 0.618 | 0.286 | 0.302 | ✅ |
| tabnet_ensemble_oof | 0.564 | 0.506 | 0.654 | 0.343 | 0.333 | 0.200 | 🚨 |
| lgbm_ensemble_oof | 0.550 | 0.545 | 0.612 | 0.606 | 0.342 | 0.305 | ✅ |
| augmentedode_transformer_oof | 0.623 | 0.653 | 0.658 | 0.650 | 0.309 | 0.263 | ✅ |
| darwin_0_oof | 0.317 | 0.336 | 0.330 | 0.313 | 0.160 | 0.159 | ✅ |
| catboost_oof | 0.591 | 0.519 | 0.563 | 0.510 | 0.346 | 0.337 | 🚨 |
| node_ensemble_oof | 0.569 | 0.556 | 0.617 | 0.607 | 0.368 | 0.314 | ✅ |
| transformer_ssl_adv_oof | 0.665 | 0.662 | 0.662 | 0.650 | 0.266 | 0.263 | ✅ |
| tcn_ssl_ensemble_oof | 0.541 | 0.490 | 0.496 | 0.500 | 0.343 | 0.336 | ✅ |
| dreamer_oof | 0.012 | 0.019 | 0.020 | 0.022 | 0.008 | 0.015 | ✅ |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.0% | 0.002 | 🚨 |
| lstm_ssl_ensemble_oof | 0.3% | 0.002 | 🚨 |
| tabnet_ensemble_oof | 0.3% | 0.007 | 🚨 |
| lgbm_ensemble_oof | 0.0% | 0.003 | 🚨 |
| augmentedode_transformer_oof | 0.0% | 0.000 | 🚨 |
| darwin_0_oof | 0.0% | 0.008 | 🚨 |
| catboost_oof | 8.2% | 0.208 | ✅ |
| node_ensemble_oof | 1.8% | 0.068 | 🚨 |
| transformer_ssl_adv_oof | 0.0% | 0.000 | 🚨 |
| tcn_ssl_ensemble_oof | 4.9% | 0.054 | 🚨 |
| dreamer_oof | 100.0% | 1.000 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0262 | 0.0236 | 0.4687 | 🚨 |
| lstm_ssl_ensemble_oof | 0.0245 | 0.0315 | 0.4028 | 🚨 |
| tabnet_ensemble_oof | 0.0405 | 0.0464 | 0.4789 | 🚨 |
| lgbm_ensemble_oof | 0.0540 | 0.0534 | 0.4957 | ✅ |
| augmentedode_transformer_oof | 0.0185 | 0.0159 | 0.3905 | 🚨 |
| darwin_0_oof | 0.0005 | 0.0003 | 0.3388 | 🚨 |
| catboost_oof | 0.0599 | 0.0752 | 0.4558 | ✅ |
| node_ensemble_oof | 0.0486 | 0.0538 | 0.4654 | 🚨 |
| transformer_ssl_adv_oof | 0.0051 | 0.0031 | 0.3857 | 🚨 |
| tcn_ssl_ensemble_oof | 0.0958 | 0.0671 | 0.5167 | ✅ |
| dreamer_oof | 0.0269 | 0.0355 | 0.4401 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | 0.437 | -0.022 | 0.478 | 0.471 | -0.948 | 0.24 | 0.445 | 0.462 | 0.185 | -0.163 |
| lstm_ssl_ensemble_oof | 0.437 | — | 0.035 | 0.348 | 0.346 | -0.681 | 0.2 | 0.361 | 0.312 | 0.149 | -0.158 |
| tabnet_ensemble_oof | -0.022 | 0.035 | — | 0.087 | 0.138 | 0.25 | 0.189 | 0.081 | 0.176 | 0.005 | -0.145 |
| lgbm_ensemble_oof | 0.478 | 0.348 | 0.087 | — | 0.488 | -0.706 | 0.363 | 0.533 | 0.511 | 0.157 | -0.169 |
| augmentedode_transformer_oof | 0.471 | 0.346 | 0.138 | 0.488 | — | -0.938 | 0.44 | 0.558 | 🚨0.921 | 0.174 | -0.196 |
| darwin_0_oof | -0.948 | -0.681 | 0.25 | -0.706 | -0.938 | — | -0.409 | -0.732 | -0.953 | -0.144 | -0.1 |
| catboost_oof | 0.24 | 0.2 | 0.189 | 0.363 | 0.44 | -0.409 | — | 0.415 | 0.497 | 0.079 | -0.098 |
| node_ensemble_oof | 0.445 | 0.361 | 0.081 | 0.533 | 0.558 | -0.732 | 0.415 | — | 0.591 | 0.171 | -0.153 |
| transformer_ssl_adv_oof | 0.462 | 0.312 | 0.176 | 0.511 | 🚨0.921 | -0.953 | 0.497 | 0.591 | — | 0.182 | -0.201 |
| tcn_ssl_ensemble_oof | 0.185 | 0.149 | 0.005 | 0.157 | 0.174 | -0.144 | 0.079 | 0.171 | 0.182 | — | -0.134 |
| dreamer_oof | -0.163 | -0.158 | -0.145 | -0.169 | -0.196 | -0.1 | -0.098 | -0.153 | -0.201 | -0.134 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 2628 | ✅ |
| lstm_ssl_ensemble_oof | 1983 | ✅ |
| tabnet_ensemble_oof | 1475 | ✅ |
| lgbm_ensemble_oof | 2981 | ✅ |
| augmentedode_transformer_oof | 126 | ✅ |
| darwin_0_oof | 2604 | ✅ |
| catboost_oof | 337 | ✅ |
| node_ensemble_oof | 2209 | ✅ |
| transformer_ssl_adv_oof | 20 | ✅ |
| tcn_ssl_ensemble_oof | 0 | ⚠️ |
| dreamer_oof | 2945 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 85.3% | 42683 |
| >0.5 | 28.9% | 14480 |
| >0.55 | 5.6% | 2800 |
| >0.6 | 0.8% | 404 |
| >0.65 | 0.1% | 26 |
| >0.7 | 0.0% | 0 |

✅ 5.6% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.181 | 0.324 | 1.000 | 16246 |
| 0.375 | 0.326 | 0.939 | 15253 |
| 0.403 | 0.328 | 0.877 | 14241 |
| 0.419 | 0.327 | 0.808 | 13121 |
| 0.430 | 0.327 | 0.739 | 12004 |
| 0.439 | 0.328 | 0.673 | 10927 |
| 0.447 | 0.329 | 0.607 | 9858 |
| 0.455 | 0.331 | 0.543 | 8819 |
| 0.462 | 0.330 | 0.474 | 7699 |
| 0.470 | 0.333 | 0.410 | 6655 |
| 0.478 | 0.333 | 0.342 | 5553 |
| 0.487 | 0.329 | 0.271 | 4402 |
| 0.497 | 0.324 | 0.200 | 3255 |
| 0.511 | 0.322 | 0.133 | 2161 |
| 0.536 | 0.329 | 0.068 | 1103 |
| 0.663 | 0.727 | 0.000 | 8 ⭐|

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.232 | 0.653 | 1.000 | 32689 ⭐|
| 0.362 | 0.654 | 0.937 | 30616 ⭐|
| 0.383 | 0.654 | 0.871 | 28477 ⭐|
| 0.397 | 0.655 | 0.807 | 26377 ⭐|
| 0.408 | 0.656 | 0.742 | 24247 ⭐|
| 0.417 | 0.658 | 0.678 | 22163 ⭐|
| 0.426 | 0.660 | 0.612 | 20022 ⭐|
| 0.435 | 0.661 | 0.548 | 17900 ⭐|
| 0.443 | 0.665 | 0.483 | 15777 ⭐|
| 0.451 | 0.670 | 0.418 | 13656 ⭐|
| 0.460 | 0.675 | 0.352 | 11493 ⭐|
| 0.469 | 0.676 | 0.283 | 9242 ⭐|
| 0.479 | 0.680 | 0.213 | 6966 ⭐|
| 0.492 | 0.682 | 0.143 | 4662 ⭐|
| 0.512 | 0.688 | 0.071 | 2325 ⭐|
| 0.639 | 0.091 | 0.000 | 0 |

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.325 | -0.350 | 9230 | 🚨 |
| 0.52 | 0.329 | -0.343 | 5196 | 🚨 |
| 0.55 | 0.331 | -0.337 | 2064 | 🚨 |
| 0.58 | 0.371 | -0.258 | 566 | 🚨 |
| 0.6 | 0.395 | -0.210 | 248 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **2064**
- Win rate: **0.331**
- Total PnL (units): **-696.0**
- Max Drawdown (units): **-710.0**
- Sharpe proxy: **-0.358**

🚨 **RED FLAG**: Max drawdown = -710.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -0.358 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | 0.257 | 70 | 4395 | 🚨 |
| bear | 0.356 | 365 | 5218 | 🚨 |
| sideways | 0.329 | 1629 | 40455 | 🚨 |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | 0.344 | 817 | 🚨 |
| mid_vol | 0.323 | 780 | 🚨 |
| high_vol | 0.323 | 467 | 🚨 |

---

_End of diagnostic report for BNBUSDT. Generated at 2026-07-12 10:32:52_

