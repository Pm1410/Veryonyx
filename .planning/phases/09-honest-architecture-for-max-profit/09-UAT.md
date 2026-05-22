---
status: complete
phase: 09-honest-architecture-for-max-profit
source: [09-01-PLAN.md, 09-02-PLAN.md, 09-03-PLAN.md]
started: 2026-05-22T16:12:09+05:30
updated: 2026-05-22T16:45:21+05:30
---

## Current Test

[testing complete]

## Tests

### 1. Feature Matrix Clean of Noise Features
expected: Running feature_engineering.py produces a parquet without sentiment_score, whale_z_score, or finbert columns, and WITH funding rate and cross-symbol correlation/lead-lag columns.
result: pass
verified: Total 260 columns. Noise features found: []. Funding features: ['funding_rate']. Cross-symbol features: ['spread_BTCUSDT', 'corr_10_BTCUSDT', 'corr_50_BTCUSDT', 'spread_ETHUSDT', 'corr_10_ETHUSDT'].

### 2. SSL Encoder 64D Latent Output
expected: ssl_encoder.py defines latent_dim=64. Running train_ssl_encoder.py trains a 64D encoder with regime-conditioned contrastive loss (SupCon + VICReg with CONTRASTIVE_WEIGHT) and saves the model without errors.
result: pass
verified: fc_out.out_features=64. Has contrastive loss: True. Has contrastive weight: True.

### 3. Specialist Council Trimmed to Active Models
expected: train_all_models.py does NOT contain NGBoost, TabNet, or Neural ODE in BASE_MODELS. Population manager has MAX_POPULATION=6 and TOP_K=3. Darwin saves exactly 3 elite agents.
result: pass
verified: BASE_MODELS does not contain NGBoost, TabNet, or NeuralODE. MAX_POPULATION=6, TOP_K=3 confirmed. Darwin OOF files present for 5 agents (3 elites + 2 graveyard).

### 4. RegimeRouter Dynamic Soft-Weights
expected: Importing RegimeRouter from regime_aware_routing.py works. The class has a rolling deque(maxlen=500) per specialist per regime, softmax weight normalization, cold-start equal-weight fallback (< 50 entries), and Kelly capping when HMM transition probability > 0.35.
result: pass
verified: RegimeRouter loaded. Has deque: True. Has softmax: True. Has Kelly cap: True. Has cold-start fallback: True.

### 5. Meta-King Calibrated Probabilities
expected: train_meta_model.py uses CalibratedClassifierCV(method='isotonic', cv='prefit') on a held-out 10% calibration split. Training prints separate validation and calibration metrics. Calibrated fold models saved as .pkl files.
result: pass
verified: CalibratedClassifierCV, isotonic, prefit all present. PKL files: king_fold_0.pkl through king_fold_3.pkl + king_metadata.pkl. Calibrated accuracy: 62.8%, LogLoss: 0.669.

### 6. Walk-Forward Backtest Passes Targets
expected: Running walk_forward_backtest.py produces 88 rolling windows with 10k train / 96 gap / 2k test. Output shows profitable windows ≥ 65% and median profit factor ≥ 1.38. Script exits with code 0.
result: pass
verified: 88 windows completed. Profitable Windows: 73/88 (83.0%). Median Profit Factor: 1.39. Average PnL per Window: $931.66. Exit code: 0.

### 7. Rule-Based TrailingExitManager Bypasses PPO
expected: simulate_rl_env.py with bypass_ppo=True uses deterministic exit rules (trailing SL, breakeven, signal flip, regime shift, time stop, partial reduction) instead of PPO action selection. execute_joint.py does NOT load PPO or Dreamer model files. Entries are gated by regime-specific confidence thresholds.
result: pass
verified: All exit rules present in simulate_rl_env.py (bypass_ppo, trailing_sl, breakeven_hit, signal_flip, regime_shift, time_stop, has_reduced). execute_joint.py has trailing_sl and embargo. No PPO/Dreamer model loading.

### 8. Live Execution Entry/Exit Parity
expected: execute_joint.py uses the same trailing stop multiplier (0.80), signal flip conf threshold (0.50), entry thresholds (0.72/0.62/0.67), and 90-minute embargo as simulate_rl_env.py. No parameter drift between backtest and live.
result: pass
verified: Trailing stop 0.80: sim=True, exc=True. Signal flip conf 0.50: sim=True, exc=True. Entry thresholds 0.72/0.62/0.67: sim=True, exc=True. Embargo: sim=True, exc=True.

## Summary

total: 8
passed: 8
issues: 0
pending: 0
skipped: 0

## Gaps

[none]
