---
last_mapped_commit: "unknown"
---
# Project Structure

## Directory Layout
- `Neuronova/` - Main module root.
  - `backtest/` - Contains the Ultimate Backtest Engine (`backtest_king.py`, `simulate_slippage.py`).
  - `config/` - YAML and JSON config files (`training_config.yaml`, `reward_config.yaml`).
  - `data/` - Local storage for raw and processed datasets (Parquet/CSV).
  - `execution/` - Execution logic (`execute_trade.py`, `paper_trade.py`).
  - `features/` - Feature extraction and generation.
  - `fetch/` - Market data fetching scripts.
  - `labeling/` - Dual labeling and target engineering logic.
  - `models/` - Specialized ML model pipelines separated by paradigm (deep, classical, RL).
  - `utils/` - Shared helper functions.

## Key Entry Points
- `models/train_all_models.py` & `run_all_models.sh`: Orchestrate the specialist model training pipeline.
- `backtest/backtest_king.py`: Validates the Meta-King's performance.
