# Phase 3: Non-Price Feature Engineering - Plan

**Wave 1: Add missing 8h rolling funding features**
- Modify `Neuronova/features/feature_engineering.py` to add `funding_rate_rolling_mean_8h` and `funding_rate_rolling_std_8h`.
- Ensure open interest (OI) and liquidation features are fully enabled (already confirmed to exist in codebase).

**Wave 2: Feature Generation execution (Grey Area Recommendation)**
- We will execute the script using a python wrapper or bash to verify the code runs.

**Verification**
- The feature generation script executes successfully and outputs the expected parquet structure.
