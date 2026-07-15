import re

with open("NEURONOVA_BLUEPRINT.md", "r") as f:
    content = f.read()

# 1. Update the Architecture Overview to include the Dashboard
arch_target = "║  │  OUTPUT: Trade execution & continuous position management       │  ║\n║  └─────────────────────────────────────────────────────────────────┘  ║\n╚═══════════════════════════════════════════════════════════════════════╝"
arch_replacement = """║  │  OUTPUT: Trade execution & continuous position management       │  ║
║  └───────────────────────────────┬─────────────────────────────────┘  ║
║                                  │                                    ║
║  ┌───────────────────────────────▼─────────────────────────────────┐  ║
║  │  LAYER 5: THE CONTROL DASHBOARD (React + FastAPI)               │  ║
║  │  Real-time visualization of Meta-King confidence, PnL, regimes, │  ║
║  │  and live model outputs. Complete system transparency.          │  ║
║  └─────────────────────────────────────────────────────────────────┘  ║
╚═══════════════════════════════════════════════════════════════════════╝"""

content = content.replace(arch_target, arch_replacement)

# 2. Update File Structure and Script Details
new_file_structure = """## 15. COMPLETE FILE STRUCTURE & SCRIPT DETAILS

```text
Veryonyx/
├── dashboard/                              ← LIVE TRADING & MONITORING DASHBOARD (React + FastAPI)
│   ├── frontend/src/App.jsx                ← React UI for real-time model monitoring
│   ├── server.py                           ← FastAPI backend serving dashboard state
│   ├── process_manager.py                  ← Manages background training/inference tasks
│   └── state_reader.py                     ← Reads PnL, logs, and live metrics from SQLite/files
│
├── Neuronova/
│   ├── NEURONOVA_BLUEPRINT.md              ← THIS MASTER REFERENCE FILE
│   ├── master_pipeline.py                  ← Top-level orchestrator for full system lifecycle
│   │
│   ├── fetch/                              ← LAYER 0: RAW DATA INGESTION
│   │   ├── fetch_all_data.py               ← Orchestrates fetching all data types
│   │   ├── fetch_funding_rates.py          ← Retrieves perpetual futures funding rates
│   │   ├── fetch_liquidations.py           ← Retrieves market liquidation events
│   │   ├── fetch_macro_data.py             ← Ingests traditional market macro data
│   │   ├── fetch_metrics.py                ← Fetches on-chain and exchange metrics
│   │   ├── fetch_ohlcv.py                  ← Standard historical price data retrieval
│   │   ├── fetch_veil_r_data.py            ← Advanced structural data fetching
│   │   ├── save_ws_data.py                 ← Real-time websocket data saver
│   │   └── sentiment_api_connector.py      ← Connects to external sentiment/news APIs
│   │
│   ├── features/                           ← LAYER 0: FEATURE ENGINEERING
│   │   ├── feature_engineering.py          ← Core technical feature generator
│   │   ├── generate_232_mtf_features.py    ← Multi-timeframe indicator computation
│   │   ├── indicators.py                   ← Base mathematical indicator definitions
│   │   ├── latent_regime_encoder.py        ← Encodes HMM regimes into latent features
│   │   ├── multi_timeframe_features.py     ← MTF aggregation and logic
│   │   ├── orderbook_microstructure.py     ← Estimates orderbook state from OHLCV
│   │   ├── realtime_features.py            ← Computes features on live stream
│   │   ├── volatility_regime_detector.py   ← Volatility state classification
│   │   └── whale_indicator.py              ← Detects anomalous volume spikes
│   │
│   ├── regime_shift/                       ← LAYER 0: REGIME DETECTION
│   │   ├── detect_market_regime.py         ← Predicts current HMM market regime
│   │   └── regime_aware_routing.py         ← Routes signals based on detected regime
│   │
│   ├── labeling/                           ← TRIPLE-BARRIER LABEL GENERATION
│   │   └── label_all_features.py           ← Generates TP/SL classification targets
│   │
│   ├── models/                             ← LAYERS 1 & 2 & 3: THE BRAINS
│   │   ├── representation_learning/        ← Layer 1: SSL PRE-TRAINING
│   │   │   └── train_ssl_encoder.py        ← Trains Transformer MAE on unlabeled data
│   │   │
│   │   ├── classical_ml/                   ← Layer 2: CLASSICAL CPU SPECIALISTS
│   │   │   ├── train_catboost.py           ← CatBoost forecaster
│   │   │   ├── train_lgbm.py               ← LightGBM forecaster
│   │   │   ├── train_ngboost.py            ← Probabilistic NGBoost forecaster
│   │   │   ├── train_node.py               ← Neural Oblivious Decision Ensembles
│   │   │   ├── train_tabnet.py             ← TabNet attentive forecaster
│   │   │   ├── train_xgb.py                ← XGBoost forecaster
│   │   │   └── utils.py                    ← Shared classical ML utilities
│   │   │
│   │   ├── predictive_models/              ← Layer 2: DEEP LEARNING GPU SPECIALISTS
│   │   │   ├── train_lstm.py               ← BiLSTM sequence forecaster
│   │   │   ├── train_tcn.py                ← Temporal Convolutional Network
│   │   │   ├── train_tft.py                ← Temporal Fusion Transformer
│   │   │   ├── train_transformer.py        ← Standard Time-series Transformer
│   │   │   └── train_neuralode_transformer.py ← Continuous-time Neural ODE
│   │   │
│   │   ├── evolutionary/                   ← Layer 2: DARWIN AGENTS
│   │   │   ├── darwin_loop.py              ← Main genetic algorithm cycle
│   │   │   ├── population_manager.py       ← Handles genome breeding/mutations
│   │   │   ├── fitness_evaluator.py        ← Computes Sharpe/Calmar for fitness
│   │   │   ├── train_darwin.py             ← Main evolutionary orchestrator
│   │   │   ├── train_agent_worker.py       ← Multiprocess worker for training agents
│   │   │   ├── seed_agent_generator.py     ← Initializes Gen 0 population
│   │   │   ├── optuna_reward_tuner.py      ← Tunes reward functions via Optuna
│   │   │   ├── regenerate_elites_oof.py    ← Generates predictions for surviving elites
│   │   │   ├── inspect_fusion.py           ← Inspects genetic lineage
│   │   │   ├── agent_wrapper.py            ← Standardizes agent interfaces
│   │   │   └── utils/                      ← Plotting and logging
│   │   │
│   │   ├── dreamer/                        ← Layer 2: WORLD MODEL
│   │   │   ├── train_world_model.py        ← Trains RSSM World Model
│   │   │   ├── train_dreamer_agent.py      ← Trains Dreamer Actor-Critic
│   │   │   ├── train_joint_model.py        ← Joint training of dynamics & behavior
│   │   │   ├── dreamer_predictor.py        ← Inference interface for Dreamer
│   │   │   ├── dreamer_rl_agent.py         ← RL behavior policy
│   │   │   ├── simulate_imagination.py     ← Latent space rollouts
│   │   │   └── reward_shaper.py            ← Custom Dreamer reward logic
│   │   │
│   │   ├── reinforcement_learning/         ← DEPRECATED / EXPERIMENTAL RL EXECUTION
│   │   │   ├── train_rl_agent.py           ← PPO agent training
│   │   │   ├── simulate_rl_env.py          ← Gymnasium trading environment
│   │   │   ├── predict_ppo_filter.py       ← Action masking
│   │   │   ├── inference_rl_agent.py       ← Live execution interface
│   │   │   ├── generate_rl_input.py        ← Builds state vectors
│   │   │   ├── feedbook_loop.py            ← RL feedback cycles
│   │   │   └── evaluate_rl_agent.py        ← Backtests RL policy
│   │   │
│   │   ├── agi_adaptation/                 ← ADVANCED COGNITIVE ADAPTATION
│   │   │   ├── adaptive_ensembling.py      ← Dynamically alters model weights
│   │   │   ├── lifelong_memory_bank.py     ← Stores historic market crisis vectors
│   │   │   ├── maml_finetune.py            ← Fast-adaptation via Meta-Learning
│   │   │   ├── meta_learn_adapt.py         ← Core adaptation loop
│   │   │   ├── online_update.py            ← Incremental continuous learning
│   │   │   └── world_model.py              ← Secondary abstraction of market dynamics
│   │   │
│   │   ├── safety_validation/              ← ADVERSARIAL ROBUSTNESS
│   │   │   └── adversarial_wrapper.py      ← Injects noise/warping during training
│   │   │
│   │   ├── market_intelligence/
│   │   │   └── train_regime_hmm.py         ← Trains the core HMM regime model
│   │   │
│   │   ├── train_all_models.py             ← AUTOMATED TRAINING ORCHESTRATOR
│   │   ├── train_meta_model.py             ← Layer 3: Trains META-KING XGBoost Ensemble
│   │   └── ssl_encoder.py                  ← Core SSL architecture definition
│   │
│   ├── backtest/                           ← SIMULATION & OPTIMIZATION
│   │   ├── backtest_king.py                ← Institutional-grade deterministic stress test
│   │   ├── sweep_king.py                   ← Grid search for TP/SL and Walk-Forward
│   │   ├── walk_forward_backtest.py        ← Deep rolling walk-forward validator
│   │   ├── full_architecture_backtest.py   ← End-to-end integration test
│   │   ├── simulate_slippage.py            ← Volatility-adjusted slippage model
│   │   ├── run_all_backtests.py            ← Legacy backtest runner
│   │   ├── run_all_models_all_symbols.py   ← Cross-asset cross-model evaluator
│   │   ├── run_optimal_backtests.py        ← Runs backtests using sweep configs
│   │   └── run_all_wf.py                   ← Orchestrator for walk-forward routines
│   │
│   ├── execution/                          ← LAYER 4: LIVE TRADING PIPELINE
│   │   ├── bybit_paper_runner.py           ← Primary Live/Paper trading daemon
│   │   ├── circuit_breaker.py              ← Halts trading on consecutive losses
│   │   ├── live_features.py                ← Connects to live streams
│   │   ├── specialist_council.py           ← Orchestrates live model inference
│   │   └── telegram_bot.py                 ← Telegram notification integration
│   │
│   ├── reporting/                          ← PERFORMANCE LOGS & REPORTS
│   │   ├── create_md_report.py             ← Generates detailed Markdown reports
│   │   ├── generate_report.py              ← Generates HTML/PDF tear sheets
│   │   ├── leaderboard.py                  ← Ranks Darwin agents & models
│   │   ├── monitor_metrics.py              ← Real-time metric tracking
│   │   └── weekly_kpi_report.py            ← Weekly automated performance summaries
│   │
│   ├── config/                             ← SYSTEM CONFIGURATIONS
│   │   ├── optimal_sl_tp_*.json            ← Discovered optimal trading parameters
│   │   ├── position_sizing.yaml            ← Kelly sizing rules
│   │   ├── regime_router_config.yaml       ← HMM regime routing logic
│   │   ├── reward_config.yaml              ← Definition of fitness metrics
│   │   └── *_credentials.yaml              ← Exchange/Telegram API keys
│   │
│   └── data/                               ← DATA STORAGE (Ignored in Git)
│       ├── raw/                            ← Fetched raw API data
│       ├── processed/                      ← Engineered features and soft predictions
│       └── models_trained/                 ← Saved joblib/pt weight files
```
"""

start_idx = content.find("## 15. COMPLETE FILE STRUCTURE")
end_idx = content.find("## 16. IMPLEMENTATION ROADMAP")

if start_idx != -1 and end_idx != -1:
    content = content[:start_idx] + new_file_structure + "\n" + content[end_idx:]

new_roadmap = """## 16. IMPLEMENTATION ROADMAP

### Phase 1: Foundation (DONE ✅)
- [x] Data fetching pipeline (Binance API + Macro/Funding data)
- [x] 232 MTF feature engineering + Microstructure
- [x] Triple-barrier labeling
- [x] Classical ML specialists (CatBoost, XGB, LGBM, NGBoost, TabNet, NODE)
- [x] Deep learning specialists (LSTM, TCN, TFT, Transformer, NeuralODE)
- [x] SSL pre-training encoder
- [x] Darwin evolutionary engine
- [x] Dreamer world model + RL extensions
- [x] Meta-King (XGBoost Master Consensus)
- [x] Backtest engine + `sweep_king` + `walk_forward_backtest`
- [x] HMM regime detection
- [x] Live React Dashboard for system monitoring

### Phase 2: Live Deployment & Tuning (IN PROGRESS 🔄)
- [x] Paper trade validation (`bybit_paper_runner.py`)
- [x] Telegram alert bot (`telegram_bot.py`)
- [x] Advanced Cognitive Adaptation (MAML, Lifelong Memory Bank, EWC)
- [ ] Optimize dashboard React components for lighter rendering
- [ ] Convert Bybit paper runner to real-money Futures execution
- [ ] Implement fully automated cron scheduler for continuous retraining

---

*Last updated: June 2026 | Blueprint Version: 3.0 | Architecture: Alpha-Prime (Living Organism Edition)*
ssh -i ~/Downloads/neuronova-key.pem neuronova@104.211.114.15
cd ~/Veryonyx
source .venv/bin/activate
python Neuronova/execution/bybit_paper_runner.py
"""

roadmap_start = content.find("## 16. IMPLEMENTATION ROADMAP")
if roadmap_start != -1:
    content = content[:roadmap_start] + new_roadmap

with open("NEURONOVA_BLUEPRINT.md", "w") as f:
    f.write(content)
print("Updated successfully.")
