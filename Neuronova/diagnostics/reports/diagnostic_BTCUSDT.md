# Diagnostic Report — BTCUSDT

> **Generated:** 2026-07-12 10:32:43  
> **Timeframe:** 15m  
> **Protocol:** Full 5-Phase R&D Diagnostic

---


## Phase 1: Data Integrity Tests


### 1.1 Leakage Detection

| Feature | |Correlation with Target| |
|---|---|
| adx_neg_1h | ✅ 0.0286 |
| lag_return_1_4h | ✅ 0.0264 |
| atr_14 | ✅ 0.0227 |
| volatility_regime | ✅ 0.0225 |
| volatility_metric | ✅ 0.0224 |
| count_long_short_ratio | ✅ 0.0224 |
| adx_neg_4h | ✅ 0.0219 |
| atr_14_1h | ✅ 0.0215 |
| obv_1d | ✅ 0.0209 |
| adx_pos | ✅ 0.0202 |
| atr_14_4h | ✅ 0.0197 |
| latent_pc_5 | ✅ 0.0194 |
| mfi_14_1h | ✅ 0.0172 |
| zscore_50_1h | ✅ 0.0171 |
| count_toptrader_long_short_ratio | ✅ 0.0169 |
| bb_width_1h | ✅ 0.0168 |
| adx_pos_1h | ✅ 0.0165 |
| rsi_14_1h | ✅ 0.0163 |
| funding_rate_zscore_72h | ✅ 0.0159 |
| vix_value | ✅ 0.0158 |

✅ Max feature-target correlation = 0.0286 (threshold: 0.3)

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
| Bars 0–5000 | 0.684 | 0.016 | 0.299 | — |
| Bars 5000–10000 | 0.644 | 0.015 | 0.340 | — |
| Bars 10000–15000 | 0.643 | 0.009 | 0.349 | — |
| Bars 15000–20000 | 0.647 | 0.009 | 0.344 | — |
| Bars 20000–25000 | 0.703 | 0.014 | 0.283 | — |
| Bars 25000–30000 | 0.680 | 0.013 | 0.307 | — |
| Bars 30000–35000 | 0.655 | 0.007 | 0.338 | — |
| Bars 35000–40000 | 0.664 | 0.020 | 0.316 | — |
| Bars 40000–45000 | 0.698 | 0.019 | 0.283 | — |
| Bars 45000–50000 | 0.684 | 0.022 | 0.294 | — |
| Bars 50000–55000 | 0.642 | 0.021 | 0.337 | — |
| Bars 55000–60000 | 0.663 | 0.042 | 0.295 | — |
| Bars 60000–65000 | 0.664 | 0.021 | 0.316 | — |
| Bars 65000–70000 | 0.666 | 0.018 | 0.316 | — |
| Bars 70000–75000 | 0.659 | 0.017 | 0.324 | — |
| Bars 75000–80000 | 0.642 | 0.049 | 0.309 | — |
| Bars 80000–85000 | 0.552 | 0.154 | 0.295 | — |
| Bars 85000–90000 | 0.664 | 0.035 | 0.301 | — |
| Bars 90000–95000 | 0.662 | 0.039 | 0.299 | — |
| Bars 95000–100000 | 0.620 | 0.067 | 0.313 | — |
| Bars 100000–105000 | 0.519 | 0.254 | 0.228 | — |
| Bars 105000–110000 | 0.532 | 0.184 | 0.284 | — |
| Bars 110000–115000 | 0.615 | 0.039 | 0.346 | — |
| Bars 115000–120000 | 0.653 | 0.028 | 0.319 | — |
| Bars 120000–125000 | 0.629 | 0.022 | 0.350 | — |
| Bars 125000–130000 | 0.657 | 0.021 | 0.322 | — |
| Bars 130000–135000 | 0.620 | 0.090 | 0.290 | — |
| Bars 135000–140000 | 0.647 | 0.019 | 0.334 | — |
| Bars 140000–145000 | 0.655 | 0.027 | 0.318 | — |
| Bars 145000–150000 | 0.623 | 0.054 | 0.322 | — |
| Bars 150000–155000 | 0.639 | 0.023 | 0.338 | — |
| Bars 155000–160000 | 0.629 | 0.050 | 0.321 | — |
| Bars 160000–165000 | 0.634 | 0.027 | 0.339 | — |
| Bars 165000–170000 | 0.645 | 0.048 | 0.307 | — |
| Bars 170000–175000 | 0.654 | 0.086 | 0.260 | — |
| Bars 175000–180000 | 0.594 | 0.110 | 0.295 | — |
| Bars 180000–185000 | 0.672 | 0.027 | 0.302 | — |
| Bars 185000–190000 | 0.565 | 0.153 | 0.282 | — |
| Bars 190000–195000 | 0.666 | 0.028 | 0.306 | — |
| Bars 195000–200000 | 0.627 | 0.055 | 0.319 | — |

✅ Max class drift from first to last window = 0.058 (threshold: 0.10)

## Phase 2: Individual Submodel Diagnostics


### 2.1 Probability Calibration Test

| Model | ECE (Long) | ECE (Short) | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 0.0943 | 0.1434 | 🚨 |
| lstm_ssl_ensemble_oof | 0.1225 | 0.3325 | 🚨 |
| tabnet_ensemble_oof | 0.2053 | 0.2947 | 🚨 |
| lgbm_ensemble_oof | 0.1337 | 0.1546 | 🚨 |
| augmentedode_transformer_oof | 0.0812 | 0.2813 | 🚨 |
| darwin_0_oof | 0.0433 | 0.2737 | 🚨 |
| catboost_oof | 0.1166 | 0.1973 | 🚨 |
| node_ensemble_oof | 0.1053 | 0.1778 | 🚨 |
| transformer_ssl_adv_oof | 0.1343 | 0.3330 | 🚨 |
| tcn_ssl_ensemble_oof | 0.2125 | 0.2701 | 🚨 |
| dreamer_oof | 0.0524 | 0.4220 | 🚨 |

### 2.2 Temporal Stability Test

| Model | Q1 Acc | Q2 Acc | Q3 Acc | Q4 Acc | Q1 F1 | Q4 F1 | Flag |
|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | 0.406 | 0.586 | 0.636 | 0.538 | 0.273 | 0.515 | ✅ |
| lstm_ssl_ensemble_oof | 0.198 | 0.316 | 0.288 | 0.320 | 0.196 | 0.281 | ✅ |
| tabnet_ensemble_oof | 0.462 | 0.404 | 0.368 | 0.330 | 0.309 | 0.249 | 🚨 |
| lgbm_ensemble_oof | 0.536 | 0.463 | 0.487 | 0.548 | 0.346 | 0.519 | ✅ |
| augmentedode_transformer_oof | 0.362 | 0.379 | 0.423 | 0.443 | 0.301 | 0.329 | ✅ |
| darwin_0_oof | 0.526 | 0.513 | 0.564 | 0.457 | 0.275 | 0.258 | 🚨 |
| catboost_oof | 0.275 | 0.395 | 0.491 | 0.459 | 0.242 | 0.409 | ✅ |
| node_ensemble_oof | 0.494 | 0.435 | 0.440 | 0.488 | 0.358 | 0.463 | ✅ |
| transformer_ssl_adv_oof | 0.270 | 0.349 | 0.261 | 0.202 | 0.215 | 0.193 | 🚨 |
| tcn_ssl_ensemble_oof | 0.385 | 0.401 | 0.406 | 0.363 | 0.310 | 0.305 | ✅ |
| dreamer_oof | 0.015 | 0.051 | 0.068 | 0.060 | 0.010 | 0.038 | ✅ |

### 2.3 Neutral Collapse Detection

| Model | Neutral Pred% | Neutral Recall | Flag |
|---|---|---|---|
| ngboost_ensemble_oof | 2.0% | 0.206 | 🚨 |
| lstm_ssl_ensemble_oof | 36.1% | 0.448 | ✅ |
| tabnet_ensemble_oof | 0.3% | 0.029 | 🚨 |
| lgbm_ensemble_oof | 3.3% | 0.276 | 🚨 |
| augmentedode_transformer_oof | 16.8% | 0.299 | ✅ |
| darwin_0_oof | 26.6% | 0.599 | ✅ |
| catboost_oof | 27.7% | 0.659 | ✅ |
| node_ensemble_oof | 14.8% | 0.420 | ✅ |
| transformer_ssl_adv_oof | 47.8% | 0.567 | ✅ |
| tcn_ssl_ensemble_oof | 28.9% | 0.521 | ✅ |
| dreamer_oof | 100.0% | 1.000 | ✅ |

### 2.4 Probability Variance Test

| Model | std_up | std_down | avg_max_conf | Flag |
|---|---|---|---|---|
| ngboost_ensemble_oof | 0.0666 | 0.0545 | 0.4647 | ✅ |
| lstm_ssl_ensemble_oof | 0.1099 | 0.1048 | 0.4677 | ✅ |
| tabnet_ensemble_oof | 0.0336 | 0.0328 | 0.4388 | 🚨 |
| lgbm_ensemble_oof | 0.0849 | 0.0795 | 0.4866 | ✅ |
| augmentedode_transformer_oof | 0.0777 | 0.0725 | 0.4330 | 🚨 |
| darwin_0_oof | 0.0110 | 0.0175 | 0.3572 | 🚨 |
| catboost_oof | 0.0932 | 0.0916 | 0.4539 | ✅ |
| node_ensemble_oof | 0.0864 | 0.0789 | 0.4548 | ✅ |
| transformer_ssl_adv_oof | 0.1556 | 0.1523 | 0.5434 | ✅ |
| tcn_ssl_ensemble_oof | 0.1685 | 0.1531 | 0.5492 | ✅ |
| dreamer_oof | 0.0039 | 0.0145 | 0.3893 | 🚨 |

## Phase 3: Ensemble Diversity Tests


### 3.1 Pairwise Error Correlation

Error correlation matrix (flag if >0.7):

| Model | ngboost_ensemble_oof | lstm_ssl_ensemble_oof | tabnet_ensemble_oof | lgbm_ensemble_oof | augmentedode_transformer_oof | darwin_0_oof | catboost_oof | node_ensemble_oof | transformer_ssl_adv_oof | tcn_ssl_ensemble_oof | dreamer_oof |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ngboost_ensemble_oof | — | -0.114 | -0.181 | 0.076 | 0.087 | 0.367 | 0.254 | 0.076 | -0.125 | 0.128 | -0.166 |
| lstm_ssl_ensemble_oof | -0.114 | — | 0.113 | 0.009 | 0.211 | -0.313 | 0.141 | 0.026 | 0.177 | 0.065 | 0.094 |
| tabnet_ensemble_oof | -0.181 | 0.113 | — | -0.059 | 0.021 | -0.521 | -0.146 | -0.01 | 0.099 | -0.075 | -0.183 |
| lgbm_ensemble_oof | 0.076 | 0.009 | -0.059 | — | 0.047 | 0.194 | 0.102 | 0.277 | -0.052 | 0.037 | -0.113 |
| augmentedode_transformer_oof | 0.087 | 0.211 | 0.021 | 0.047 | — | -0.044 | 0.227 | 0.113 | 0.087 | -0.017 | -0.053 |
| darwin_0_oof | 0.367 | -0.313 | -0.521 | 0.194 | -0.044 | — | 0.18 | 0.081 | -0.346 | 0.066 | 0.042 |
| catboost_oof | 0.254 | 0.141 | -0.146 | 0.102 | 0.227 | 0.18 | — | 0.127 | -0.001 | 0.121 | 0.13 |
| node_ensemble_oof | 0.076 | 0.026 | -0.01 | 0.277 | 0.113 | 0.081 | 0.127 | — | 0.09 | 0.027 | -0.022 |
| transformer_ssl_adv_oof | -0.125 | 0.177 | 0.099 | -0.052 | 0.087 | -0.346 | -0.001 | 0.09 | — | 0.086 | 0.168 |
| tcn_ssl_ensemble_oof | 0.128 | 0.065 | -0.075 | 0.037 | -0.017 | 0.066 | 0.121 | 0.027 | 0.086 | — | 0.067 |
| dreamer_oof | -0.166 | 0.094 | -0.183 | -0.113 | -0.053 | 0.042 | 0.13 | -0.022 | 0.168 | 0.067 | — |

### 3.2 Unique Correct Prediction Test

| Model | Unique Correct Preds | Flag |
|---|---|---|
| ngboost_ensemble_oof | 3821 | ✅ |
| lstm_ssl_ensemble_oof | 523 | ✅ |
| tabnet_ensemble_oof | 6113 | ✅ |
| lgbm_ensemble_oof | 3572 | ✅ |
| augmentedode_transformer_oof | 1260 | ✅ |
| darwin_0_oof | 600 | ✅ |
| catboost_oof | 503 | ✅ |
| node_ensemble_oof | 2133 | ✅ |
| transformer_ssl_adv_oof | 1936 | ✅ |
| tcn_ssl_ensemble_oof | 169 | ✅ |
| dreamer_oof | 1527 | ✅ |

## Phase 4: King Meta Diagnostics


### 4.1 King Confidence Distribution

| Threshold | % of Bars | # Bars |
|---|---|---|
| >0.45 | 98.8% | 43153 |
| >0.5 | 94.0% | 41059 |
| >0.55 | 82.3% | 35946 |
| >0.6 | 65.6% | 28665 |
| >0.65 | 46.0% | 20096 |
| >0.7 | 26.5% | 11568 |

✅ 82.3% of bars above 0.55 confidence (threshold: 2%)

### 4.2 King Precision-Recall Curve


**Long Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.022 | 0.298 | 1.000 | 13026 |
| 0.187 | 0.310 | 0.972 | 12655 |
| 0.223 | 0.313 | 0.910 | 11858 |
| 0.244 | 0.316 | 0.846 | 11024 |
| 0.261 | 0.319 | 0.783 | 10203 |
| 0.277 | 0.321 | 0.719 | 9360 |
| 0.292 | 0.322 | 0.648 | 8438 |
| 0.306 | 0.323 | 0.577 | 7514 |
| 0.321 | 0.325 | 0.509 | 6633 |
| 0.336 | 0.327 | 0.438 | 5707 |
| 0.351 | 0.322 | 0.360 | 4692 |
| 0.367 | 0.316 | 0.283 | 3681 |
| 0.385 | 0.307 | 0.206 | 2686 |
| 0.406 | 0.304 | 0.136 | 1770 |
| 0.435 | 0.306 | 0.068 | 892 |
| 0.624 | 0.000 | 0.000 | 0 |

**Short Precision-Recall:**
| Threshold | Precision | Recall | Estimated Trades |
|---|---|---|---|
| 0.029 | 0.639 | 1.000 | 27918 ⭐|
| 0.463 | 0.666 | 0.972 | 27132 ⭐|
| 0.514 | 0.667 | 0.904 | 25243 ⭐|
| 0.543 | 0.666 | 0.833 | 23266 ⭐|
| 0.566 | 0.665 | 0.763 | 21304 ⭐|
| 0.586 | 0.668 | 0.696 | 19442 ⭐|
| 0.605 | 0.672 | 0.630 | 17596 ⭐|
| 0.623 | 0.675 | 0.563 | 15728 ⭐|
| 0.639 | 0.679 | 0.496 | 13842 ⭐|
| 0.656 | 0.686 | 0.429 | 11983 ⭐|
| 0.673 | 0.691 | 0.360 | 10054 ⭐|
| 0.690 | 0.693 | 0.289 | 8072 ⭐|
| 0.708 | 0.698 | 0.218 | 6094 ⭐|
| 0.728 | 0.702 | 0.146 | 4087 ⭐|
| 0.752 | 0.695 | 0.072 | 2023 ⭐|
| 0.837 | 1.000 | 0.000 | 3 ⭐|

### 4.3 Kelly Criterion Edge Test

| Threshold | Win Rate | Kelly Fraction | Trades | Flag |
|---|---|---|---|---|
| 0.5 | 0.221 | -0.557 | 262 | 🚨 |
| 0.52 | 0.120 | -0.761 | 142 | 🚨 |

### 4.4 Drawdown Simulation (Long, thresh=0.55)

- Total trades: **38**
- Win rate: **0.053**
- Total PnL (units): **-34.0**
- Max Drawdown (units): **-33.0**
- Sharpe proxy: **-1.977**

🚨 **RED FLAG**: Max drawdown = -33.0 units (threshold: -20)
🚨 **RED FLAG**: Sharpe proxy = -1.977 (threshold: 0.05)

## Phase 5: Regime Robustness Tests


### 5.1 Bull/Bear/Sideways Performance

| Regime | Long Acc | Trades | Total Bars | Flag |
|---|---|---|---|---|
| bull | — | 0 | 3005 | ⚠️ too few |
| bear | 0.000 | 20 | 3755 | 🚨 |
| sideways | — | 18 | 36932 | ⚠️ too few |

### 5.2 Volatility Regime Performance

| Vol Regime | Long Acc | Trades | Flag |
|---|---|---|---|
| low_vol | — | 3 | ⚠️ too few |
| mid_vol | — | 15 | ⚠️ too few |
| high_vol | 0.000 | 20 | 🚨 |

---

_End of diagnostic report for BTCUSDT. Generated at 2026-07-12 10:32:45_

