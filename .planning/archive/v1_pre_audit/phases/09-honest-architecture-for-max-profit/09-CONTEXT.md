# Phase 9: Honest Architecture for Max Profit - Context

**Gathered:** 2026-05-22
**Status:** Ready for planning

<domain>
## Phase Boundary

Simplify execution layer complexity and focus strictly on Meta-King forecasts, calibrated Kelly sizing, regime-gated entry thresholds, and a rule-based trailing exit manager to maximize trading profitability, bypassing RL agents entirely in the active trade execution loop.

</domain>

<decisions>
## Implementation Decisions

### 1. Regime-Specialist Router (Dynamic Soft-Weighted Voting)
- **D-01 (Dynamic Router Weights):** Specialist forecasts are combined using a soft-weighted voting system rather than strict mapping. Weights are dynamically updated based on rolling accuracy (deque maxlen=500) per HMM regime state, using softmax normalization.
- **D-02 (Regime Uncertainty Cap):** When the HMM regime transition probability is high (> 0.35), the maximum allowed position sizing is throttled (capping Kelly at `max_kelly = 0.10`) to mitigate boundary misclassification risk.

### 2. Regime-Gated Confidence Thresholds
- **D-03 (Two-Phase Threshold Deployment):**
  - **Phase 1 (Live Start):** Employ conservative static confidence thresholds by regime: Crab (0.68), Trending (0.58), and Explosive (0.75).
  - **Phase 2 (Post-3M Live):** Deploy a walk-forward optimizer to tune regime thresholds using live out-of-sample data, ensuring the explosive regime threshold never falls below 0.70 to protect against extreme tail events.

### 3. Walk-Forward Validation Setup
- **D-04 (Rolling Window Splits):** Walk-forward validation will utilize a rolling training window of 10,000 candles (104 days on 15m) and a 2,000 candle step size, with a mandatory 96-candle (24-hour) gap between training and testing to prevent lookahead label leakage.
- **D-05 (Edge Verification Metrics):** Evaluate validation runs using: Median monthly PnL, % profitable windows (>65% required), Median profit factor (>1.4 required), Worst window (drawdown check), and consistency (Sharpe).

### 4. Rule-Based Trailing Exit Manager (No RL)
- **D-06 (RL Bypass on Exit):** Entirely bypass RL execution for exits. Implement a deterministic `TrailingExitManager` governed by:
  - Standard TP/SL hits.
  - Regime flip exit (exit early if HMM state shifts).
  - Signal degradation exit (exit early if Meta-King flips direction against open trade).
  - Time-based exit (close stagnant trades after 20 hours).
  - Partial reduction (lock in 50% profit at 75% of TP target).

### Antigravity's Discretion
- The agent has full discretion to define specific mathematical parameters for rolling accuracy smoothing and to fine-tune the rule-based exit criteria.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Execution Architecture
- `NEURONOVA_BLUEPRINT.md` §13 — Profit-Boosting Upgrades (All Free & Local).
- `NEURONOVA_BLUEPRINT.md` §14 — Live Trading Architecture.

### Codebase Entry Points
- `Neuronova/models/reinforcement_learning/simulate_rl_env.py` — Current simulation environment (to be modified or referenced).
- `Neuronova/models/reinforcement_learning/train_rl_agent.py` — Current RL agent entry point.
- `Neuronova/models/train_meta_model.py` — Meta-King training script.
- `Neuronova/backtest/backtest_king.py` — Backtesting script for Meta-King signals.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `MultiTFMultiSymbolEnv` in `simulate_rl_env.py`: Refactor or extract parts to form the environment/backtest simulator for the new rule-based execution.
- HMM regime predictions in the features dataset: Used by the router and threshold manager.

### Established Patterns
- Dynamic prediction aggregations and soft prediction alignments in `train_meta_model.py`.

### Integration Points
- `backtest_king.py`: Hook the `RegimeRouter` and `TrailingExitManager` directly into the backtest engine to validate the new profit metrics.
- `execute_trade.py` / `feedbook_loop.py`: Update the live/simulation execution loops to utilize the rule-based manager and dynamic thresholds.

</code_context>

<specifics>
## Specific Ideas
- Dynamic calibration of the Meta-King probability values (e.g. Temperature Scaling using `CalibratedClassifierCV`) should be integrated into the Meta-King pipeline so that the output probabilities correspond to real frequencies.
- Simplify SSL pre-training: latent dimensions reduced from 128 to 64, and add regime contrastive loss in training.

</specifics>

<deferred>
## Deferred Ideas
- None — discussion stayed within phase scope.

</deferred>

---

*Phase: 09-honest-architecture-for-max-profit*
*Context gathered: 2026-05-22*
