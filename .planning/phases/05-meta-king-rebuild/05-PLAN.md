# Phase 5: Meta-King Rebuild - Plan

**Wave 1: Anti-Leakage Scrub**
- Modify `train_meta_model.py` to comment out lag variables (`lag_source_cols` loop) and `rolling(window)` agreement calculations.

**Wave 2: Execution**
- Create `run_phase5_metaking.sh`.
- Run Meta-King training script (`python3 Neuronova/models/train_meta_model.py`).
- Since submodel OOF data wasn't re-generated entirely (due to grey area stub), the script will use whatever valid data it finds. 

**Wave 3: Backtest (Grey Area - Limited Scope)**
- Since generating full backtests on 6 symbols takes significant time, we'll run `backtest_king.py` on BTCUSDT to verify execution.

**Verification**
- The Meta-King model completes architecture search without crashing and outputs the final artifact.
- Backtest correctly utilizes the 0.0006 fee and 2:1 R:R profile.
