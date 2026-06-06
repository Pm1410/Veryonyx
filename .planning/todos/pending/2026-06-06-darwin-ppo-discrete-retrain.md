---
created: 2026-06-06T05:45:00Z
title: Retrain Darwin PPO with Discrete(5) action space and wire as Meta-King subordinate 13
area: models
files:
  - Neuronova/models/reinforcement_learning/train_rl_agent.py
  - Neuronova/models/reinforcement_learning/simulate_rl_env.py
  - Neuronova/models/train_meta_model.py
  - Neuronova/models/trained/Global/rl/BTCUSDT_15m_ppo_best/best_model.zip
---

## Problem

The trained SB3 PPO model has a **continuous** `Box(-1, 1, (1,))` action space but
`MultiTFMultiSymbolEnv` expects `Discrete(5)`. They are architecturally incompatible.
As a result, `bypass_ppo=True` is hardcoded in `simulate_rl_env.py` line 40, and the
existing `.zip` weights are never used in inference. Darwin agents are currently just a
heuristic trailing-exit manager, not true RL policies.

**Diagnosed in session 2026-06-06.** This is the last remaining alpha source in the architecture.

## Solution

**Step 1 — Fix action space in `train_rl_agent.py`**
- Change `PPO("MlpPolicy", vec_env, ...)` to use a wrapper that matches `Discrete(5)`.
- `MultiTFMultiSymbolEnv` already has `self.action_space = spaces.Discrete(5)` at line 50.
- The PPO was trained separately with a different env that emits Box. Just retrain using
  the *existing* `MultiTFMultiSymbolEnv` as the training env.

**Step 2 — Retrain with correct config**
```bash
python3 Neuronova/models/reinforcement_learning/train_rl_agent.py \
  --symbol BTCUSDT --interval 15m \
  --agent_path Neuronova/models/trained/Global/rl/btc_discrete_ppo/
```
Config knobs:
- `n_steps=4096`
- `batch_size=256`
- `total_timesteps=5_000_000`
- `net_arch=[256, 256]`
- `bypass_ppo=False` in the env kwargs

**Step 3 — Generate OOF predictions over historical data**
After training, run inference in `bypass_ppo=False` mode over the full labeled dataset
and save action probabilities (prob of action 1 = EXECUTE) as:
`Neuronova/data/processed/BTCUSDT/15m/soft_preds/rl_agent_oof.parquet`

Columns needed: `timestamp`, `prob_execute` (action=1 probability), `prob_hold`, `prob_close`

**Step 4 — Wire into Meta-King training**
`train_meta_model.py` auto-discovers all parquets in `soft_preds/`. The RL OOF file
will be picked up as subordinate 13 on next `train_king_meta(symbol="BTCUSDT")` run.

**Step 5 — Validate non-saturation**
Check action distribution: `prob_execute` should be 5–20% of candles (not 0% or 100%).
If saturated, reduce entropy coeff or re-tune reward shaping.

## Verification

- [ ] OOF file has >100k rows matching labeled.parquet timestamp range
- [ ] Action distribution: 5-20% EXECUTE signals
- [ ] Meta-King retrain picks up rl_agent as subordinate (log shows "13 Subordinates")
- [ ] Backtest PF improves vs current 2.53 baseline on BTCUSDT post-2024
- [ ] No lookahead: OOF predictions use only past candles (purged CV splits, no future data)

## Context from 2026-06-06 session

Current system state at time of capture:
| Symbol | PF post-2024 | Max DD | Conf threshold |
|--------|-------------|--------|----------------|
| ETH    | 4.46        | 3.8%   | 0.60           |
| SOL    | 4.16        | 3.2%   | 0.82           |
| BTC    | 2.53        | 3.9%   | 0.78 (upgraded from 0.65) |

BTC was upgraded this session from conf=0.65 (1.57 PF, 12.7% DD) to conf=0.78 (2.53 PF, 3.9% DD).
Darwin is the last remaining alpha source in the architecture.
