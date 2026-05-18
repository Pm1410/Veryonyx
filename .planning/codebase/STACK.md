---
last_mapped_commit: "unknown"
---
# Tech Stack

## Overview
Neuronova is a highly-sophisticated machine learning algorithmic trading platform. It relies on a multi-model ensemble (Meta-King) combining deep learning, classical ML, and reinforcement learning.

## Core Stack
- **Language:** Python (3.11+)
- **Data Manipulation:** pandas, numpy, pyarrow, fastparquet
- **Machine Learning (Classical):** scikit-learn, joblib, CatBoost, XGBoost, LightGBM, NGBoost, TabNet
- **Deep Learning / RL:** PyTorch (assumed for Transformer/LSTM), Gymnasium (custom trading environments)
- **Data Persistence:** Parquet, JSON, YAML for config

## Key Dependencies
- `ccxt`: Cryptocurrency exchange integrations
- `fastparquet`, `pyarrow`: High-performance data storage
- `scipy`, `scikit-learn`: Analytics and preprocessing
- `aiohttp`, `websockets`: Async data fetching and trading

## Infrastructure & Configuration
- Configs are stored as `.yaml` and `.json` in `config/` (e.g. `training_config.yaml`, `optimal_sl_tp_BTCUSDT.json`).
- Shell scripts (e.g., `run_all_models.sh`) orchestrate training.
