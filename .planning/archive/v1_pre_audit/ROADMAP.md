# Roadmap: Neuronova

## Phase 1: Data Engine & Foundation
- Complete Layer 0 pipeline integration.
- Implement FinBERT sentiment feature.
- Train SSL encoder and establish the baseline embeddings.

## Phase 2: Specialist Council Orchestration
- Finalize the sequential training pipeline for all 16 specialist models.
- Guarantee strict VRAM limits are respected.
- Generate valid, non-leaking Out-Of-Fold (OOF) artifacts for the ensemble.

## Phase 3: Meta-King Assembly & Training
- Build the 1,300 feature matrix for the Meta-King.
- Run hyperparameter sweeps and SHAP pruning for optimal performance.
- Validate through the Ultimate Backtest Engine.

## Phase 4: Execution Executive (RL & Live)
- Complete PPO agent and Dreamer World Model integration.
- Hook the pipeline up to the live execution API via CCXT.
- Run live paper-trading validation for 30 days.

### Phase 5: Ultimate World Model

**Goal:** Implement the Recurrent State Space Model (RSSM) and Actor-Critic architectures for the Dreamer World Model, dreaming up imagined trade trajectories to optimize sample efficiency.
**Requirements**:
- Implement train_world_model.py to train RSSM using deterministic state h_t (128-dim) and stochastic state z_t (32-dim) on local GPU hardware.
- Implement train_dreamer_agent.py with actor-critic models executing imagined trade rollouts over a 15-step horizon.
- Interface the World Model with the inference step to simulate the next 5 candles in imagination before execution in real markets.
**Depends on:** Phase 4
**Plans:** 0/1 plans complete

Plans:
- [x] Refactor RSSM, update dynamic paths, run rollouts, and train offline PPO Actor-Critic (Completed 2026-05-18)

### Phase 6: 3 ultimate darwin agents

**Goal:** Maintain exactly 10 active agents, preserved elites as-is, retired weak ones to graveyard, and adaptive parameter learning mutations centered on elites and shifted away from graveyard parameters.
**Requirements:** locked via 06-CONTEXT.md
**Depends on:** Phase 5
**Plans:** 1 plan

Plans:
- [x] Implement adaptive parameter generator feedback, elite preservation training bypass, and sequential evaluations. [.planning/phases/06-3-ultimate-darwin-agents/06-PLAN.md](file:///home/prateek/Code/personal/Veryonyx/.planning/phases/06-3-ultimate-darwin-agents/06-PLAN.md)

## Phase 7: Ultimate Meta Model (King)
- Ingest every column from `labelled.parquet`.
- Consume OOF soft predictions from all 16 specialist sub‑models without data leakage.
- Train the Meta‑King ensemble based on the full feature set.
- Generate `king_oof` artifacts for backtesting.
- Integrate the meta‑model into the prediction section of the architecture per blueprint.
## Phase 8: Ultimate Execution Layer
- Build the final PPO RL Agent to serve as the Execution Executive, evaluating trades against account state, fees, and margin.
- Integrate the Dreamer Actor to simulate (imagine) 15-step trade trajectories to filter out low EV signals.
- Implement dynamic Kelly criterion for position sizing, bounded by confidence and volatility context.
- Finalize the action space (HOLD, LONG, SHORT, CLOSE, REDUCE) based on the comprehensive 16-feature observation state.
- Output final live execution directives to the API.

### Phase 9: Honest Architecture for Max Profit

**Goal:** Simplify execution layer complexity and focus strictly on Meta-King forecasts, calibrated Kelly sizing, regime-gated entry thresholds, and a simplified exit-only RL agent to maximize trading profitability.
**Requirements**:
- Add funding rate signal features to Layer 0.
- Add BTC dominance and cross-symbol lead-lag features to Layer 0.
- Simplify SSL pre-training latent size to 64-dim and add regime-conditioned contrastive loss.
- Streamline Specialist Council to 10 specialists, cutting ngboost, tabnet, neuralode, fusionencoder, and 2 darwin agents.
- Implement a Regime-Specialist Router to route forecasts dynamically.
- Implement Meta-King calibration using Temperature Scaling / CalibratedClassifierCV.
- Implement Dynamic Confidence Thresholds by market regime.
- Build walk-forward validation for robust parameter and confidence-threshold testing.
- Redesign execution layer to bypass RL entry, gating entry strictly by regime-specific confidence thresholds and calibrated Kelly sizing, with a simple exit-only RL agent.
**Depends on:** Phase 8
**Plans:** 3 plans

Plans:
- [ ] Implement Layer 0/1 Upgrades (Feature Integration & SSL Latent Dimensionality Reduction) [.planning/phases/09-honest-architecture-for-max-profit/09-01-PLAN.md](file:///home/prateek/Code/personal/Veryonyx/.planning/phases/09-honest-architecture-for-max-profit/09-01-PLAN.md)
- [ ] Implement Specialist Council Streamlining & Regime Router [.planning/phases/09-honest-architecture-for-max-profit/09-02-PLAN.md](file:///home/prateek/Code/personal/Veryonyx/.planning/phases/09-honest-architecture-for-max-profit/09-02-PLAN.md)
- [ ] Implement Meta-King Calibration, Walk-Forward Validation, & Exit Management [.planning/phases/09-honest-architecture-for-max-profit/09-03-PLAN.md](file:///home/prateek/Code/personal/Veryonyx/.planning/phases/09-honest-architecture-for-max-profit/09-03-PLAN.md)

### Phase 10: Full Architecture Backtest and Dynamic TPSL

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 9
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 10 to break down)

### Phase 11: Paper Trading with BYBIT account

**Goal:** Connect the validated architecture to a Bybit paper trading account, log every trade with full metadata, and compare live execution against backtest expectations over 4 weeks before making a go-live capital decision.
**Depends on:** Phase 10
**Plans:** 3 plans

#### Setup Requirements

**Trade Log Schema** — every trade must record:
```python
trade_log = {
    "timestamp":             str,
    "symbol":                str,
    "direction":             int,    # +1 or -1
    "entry_price":           float,
    "exit_price":            float,
    "pnl_pct":               float,  # after fees
    "exit_reason":           str,
    "confidence":            float,
    "regime":                int,
    "atr_at_entry":          float,
    "tp_set":                float,
    "sl_set":                float,
    "hours_held":            float,
    "backtest_expected_pnl": float,  # what backtest predicted for similar setups
}
```

**Weekly KPIs to Compare Against Backtest:**
| Metric | Backtest Baseline | Pause Threshold |
|--------|------------------|-----------------|
| Profit Factor | 1.22 | < 0.90 → something broken |
| Win Rate | 51% | < 42% → model degraded |
| R:R Ratio | 1.17 | < 0.90 → TP/SL wrong in live conditions |

**Circuit Breakers:**
```python
PAPER_TRADE_CIRCUIT_BREAKERS = {
    "consecutive_losses":    7,     # pause 48h if 7 SL hits in a row
    "weekly_drawdown":      -0.08,  # pause if down 8% in a week
    "model_retrain_trigger": 14,    # retrain everything after 14 days
}
```

**Observation Schedule:**
- **Week 1–2:** Observe only. Do NOT touch parameters.
- **Week 3–4:** Compare live vs backtest trade-by-trade.
  - Are exit reasons matching? (`time_stop` ≈ 16%, `tp` ≈ 23%)

**Decision Gate (after 4 weeks):**
| Live PF | Decision |
|---------|----------|
| > 1.10 | Go live with 20% of intended capital |
| 0.95–1.10 | Paper trade 2 more weeks; check regime drift |
| < 0.95 | Structural issue — do NOT go live |

Plans:
- [ ] Core paper trading infrastructure: REST poller, CircuitBreaker, 14-field CSV logger → `11-01-PLAN.md`
- [ ] Bybit demo config + expected PnL lookup table builder → `11-02-PLAN.md`
- [ ] Weekly KPI report with live-vs-backtest comparison and go/no-go gate → `11-03-PLAN.md`

### Phase 12: Live Feature Extraction Pipeline

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 11
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 12 to break down)

### Phase 13: Low-Latency Inference & Execution Engine

**Goal:** Build the production-grade, real-time inference loop that is the beating heart of the live bot. On every closed 15m candle the system must: (1) inspect the previous and current candle for context, (2) fan out to all 10 specialist sub-models for soft predictions, (3) hand everything — raw features + soft preds — to Meta-King for a final directional decision, and (4) issue a BUY or SELL order (or hold) through the Bybit demo API. Exit logic is governed exclusively by the walk-forward-validated `TrailingExitManager` from `backtest/backtest_trailing_manager.py`.

**Requirements**:
- Candle-gated polling: wait for 15m candle close (+10 s buffer), read `previous_candle` and `current_candle` for momentum/gap context before running any model.
- Specialist fan-out: call `SpecialistCouncil._load_all_specialists()` at startup; at inference time call `get_all_predictions_safe()` from `execution/live_features.py` to collect soft-pred dicts for all 10 specialists; tolerate up to 3 failures with neutral imputation.
- Meta-King inference: build the `meta_row` (features + all specialist `{name}_prob_*` columns), align to `council.meta_features` exact column order, call `meta_king.predict_proba()` to produce `(prob_down, prob_neutral, prob_up)`.
- Entry decision: apply regime-specific confidence thresholds (`REGIME_THRESHOLDS`) from `bybit_paper_runner.py`; if threshold met, compute TP/SL via `compute_tpsl()` from `backtest/backtest_trailing_manager.py`, check R:R ≥ 2.0, size via `kelly_position_size()` from `backtest/full_architecture_backtest.py`, then call `place_demo_order()` on Bybit demo API.
- Exit management: on every candle for an open position, call `TrailingExitManager.check_exit()` — which implements: take-profit, stop-loss, trailing-stop (activates at 50% TP), regime-flip, 32h time-stop, and signal-flip exits. No RL agent in the exit path.
- Circuit breakers: integrate `CircuitBreaker` from `execution/circuit_breaker.py` — pause on 7 consecutive SL hits or −8% weekly drawdown.
- Logging: write every closed trade as 14-field CSV row via `utils/paper_trade_logger.py`; include `backtest_expected_pnl` from `logs/backtest_expected_pnl_table.csv`.
- Script inventory integration: ensure Phase 13 does NOT duplicate logic from `execute_joint.py` (legacy RL/Dreamer execution — retired), `signal_to_order.py` (legacy simple order layer), `paper_trade.py` (legacy stub); the canonical runner is `bybit_paper_runner.py` which wires all the above together.
- Performance targets: latency from candle-close to order-placed < 5 s on CPU; zero uncaught exceptions over a 24 h soak test.

**Depends on:** Phase 12
**Plans:** 1 plan | ✅ Complete

Plans:
- [x] 13-01: Low-Latency Inference Engine (multi-fold King, ThreadPool specialists, candle context block)

### Phase 14: Interactive Trading Dashboard - Real-Time Trade Monitoring, Control Center & Retraining Hub

**Goal:** Build the Neuronova Command Dashboard — a FastAPI + WebSocket backend + glassmorphism single-page UI that replaces the terminal entirely. Monitor live BTC/ETH/SOL positions in real-time, view trade history and KPIs, start/stop runners per symbol, trigger full or per-specialist retraining, and watch live stdout logs — all from a browser tab.
**Requirements**: FastAPI backend reads active_position.json + monthly CSV logs; WebSocket pushes state every 2s; process manager spawns/kills runners and training scripts; dark glassmorphism design (#0a0e1a base, neon cyan/green/red, frosted glass cards, Chart.js equity curve).
**Depends on:** Phase 13
**Plans:** 1/1 plans complete

Plans:
- [x] 14-01: Full dashboard — backend (FastAPI+WebSocket+ProcessManager) + frontend (glassmorphism UI, symbol cards, KPI bar, equity curve, trade table, control panel, log panel) [.planning/phases/14-interactive-trading-dashboard-real-time-trade-monitoring-control-center-retraining-hub/14-01-PLAN.md]

### Phase 15: Implement Live Trading Safeguards

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 14
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 15 to break down)

### Phase 16: Telegram Bot for Remote Server and Inference Control

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 15
**Plans:** 1/1 plans complete

Plans:
- [x] TBD (run /gsd-plan-phase 16 to break down) (completed 2026-06-01)

### Phase 17: VEIL-R (Volatility Expansion Intelligence Layer - Research)

**Goal:** Execute cross-asset backtests (BTC, ETH, BNB, DOGE) to prove footprint universality.
**Requirements**: TBD
**Depends on:** Phase 16
**Plans:** 1 plans

Plans:
- [x] Test A: Feature Importance Check
- [x] Test B: Universal Microstructure Footprint (Pass)
- [x] Test C: Frozen Temporal Test (Fail - Absolute scaling decayed)

### Phase 18: Adversarial Backtesting and Stress Tests (COMPLETED)

**Goal:** Stress-test the VEIL-RA3 state machine under delayed execution, randomized entry latency, and hard friction scales.
**Requirements**: TBD
**Depends on:** Phase 17
**Plans:** 1 plans

Plans:
- [x] Test B: One-Bar Delay Attack (Pass - smooth decay)
- [x] Test E: Hard Friction Attack (Pass - survives up to 20 bps)
- [x] Test F: Randomized Execution Simulation (Pass - 1,000 universes positive median EV)

### Phase 19: VEIL-R Live Forward Validation

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 18
**Plans:** 0 plans

Plans:
- [ ] TBD (run /gsd-plan-phase 19 to break down)

### Phase 20: Create master pipeline orchestration script with toggleable components

**Goal:** [To be planned]
**Requirements**: TBD
**Depends on:** Phase 19
**Plans:** 1/1 plans complete

Plans:
- [x] TBD (run /gsd-plan-phase 20 to break down) (completed 2026-06-06)

---
*Last updated: 2026-05-22 after Phase 9 plans breakdown*


### Phase 17.1: VEIL-RA Regime Adaptation (COMPLETED)

**Goal:** Prove edge survives without absolute scales via relative rank mapping.
**Requirements**: TBD
**Depends on:** Phase 17
**Plans:** 1 plans

Plans:
- [x] RA1: Rank-Normalized XGB (Fail)
- [x] RA2: Window-Normalized XGB (Fail)
- [x] RA3: State Machine Baseline (Pass)
- [x] Gate X: Risk & Economic PnL Validation (Pass)

### Phase 17.2: VEIL-R Killer Validation (COMPLETED)

**Goal:** Execute the final two killer tests: True Walk-Forward Retraining and Exchange Independence Validation.
**Requirements**: TBD
**Depends on:** Phase 17.1
**Plans:** 2 plans

Plans:
- [x] Test 1: Full Walk-Forward Retraining (Pass)
- [x] Test 2: Exchange Independence (Bybit/OKX Verification) (Pass)

### Phase 19: VEIL-R Live Forward Validation (INSERTED)

**Goal:** Hook the D1 + RA3 logic to live exchange websockets and execute 20-30 real-time paper trades to check for API timestamp drift or fill anomalies.
**Requirements**: TBD
**Depends on:** Phase 18
**Plans:** 1 plans

Plans:
- [ ] Test Z: Live Forward Paper Trading (30-60 Days)

