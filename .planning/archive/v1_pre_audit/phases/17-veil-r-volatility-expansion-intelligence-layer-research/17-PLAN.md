---
gap_closure: false
cross_ai: false
wave: 1
---

<objective>
Subject the D1 → Armed State → Sniper architecture to extremely harsh statistical and economic validation. The objective is to demonstrate that the mechanism remains profitable under frozen parameters across multiple years and multiple assets, graduating the discovery from an "interesting backtest" to a "candidate production alpha source".
</objective>

<files_modified>
- Neuronova/fetch/experiment_veil_r_test_a.py
- Neuronova/fetch/experiment_veil_r_test_b.py
- Neuronova/fetch/experiment_veil_r_test_c.py
</files_modified>

<tasks>
1. Create `experiment_veil_r_test_a.py` to implement strict temporal stability validation (Year-by-Year Walk Forward) on SOLUSDT. Ensure robust probability calibration for each year subset, or fall back to pooling to ensure sufficient liquidation bottom samples.
2. Create `experiment_veil_r_test_b.py` to apply the exact same D1 + E4 pipeline to BTCUSDT, ETHUSDT, BNBUSDT, and DOGEUSDT. Verify if the liquidation footprint (OI flush, volume spike, taker imbalance) appears universally. Note: ensure data for these assets is available or use existing datasets if possible.
3. Create `experiment_veil_r_test_c.py` for the Frozen Model Test. Train the D1 and Sniper models exactly once on early data (e.g., 2021-2022) and run forward blindly through subsequent years without retraining, logging the performance.
</tasks>
