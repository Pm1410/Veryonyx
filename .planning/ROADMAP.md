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

---
*Last updated: 2026-05-22 after Phase 9 plans breakdown*

