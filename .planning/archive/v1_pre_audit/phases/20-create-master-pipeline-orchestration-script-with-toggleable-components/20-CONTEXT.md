# Phase 20: Create master pipeline orchestration script with toggleable components - Context

**Gathered:** 2026-06-06
**Status:** Ready for planning

<domain>
## Phase Boundary

A master orchestration pipeline script to run the full training, evaluation, walk-forward testing, and deployment lifecycle. It features toggleable components (via CLI flags), strict backtest deployment gating rules, saving artifacts in a vault, and detailed Telegram notifications on cycle completion.

</domain>

<decisions>
## Implementation Decisions

### CLI Toggles
- Use flag-style toggles for script execution: `--skip-fetch`, `--skip-train`, `--skip-backtest`.

### Deployment Criteria (Hard Rules)
- A model is deployable if and only if ALL four conditions are met simultaneously:
  1. Profit Factor (full cycle) > 2.50
  2. Profit Factor (post-2024) > 2.00
  3. Max Drawdown (full cycle) < 8.00%
  4. Walk-forward profitable windows > 65%
- Additional Hard Rule: Pre-2024 PF must be within 1.5x of post-2024 PF (ratio <= 1.5).

### Automation
- Walk-forward testing must be executed automatically as part of the backtest cycle.
- The script must absolutely compare the newly generated model metrics with the previously deployed model's metrics before redeploying.

### State / Artifact Management (Vault)
- Store the configs and metrics of currently running/deployed models in a new folder located at `Neuronova/vault`.

### Notification Method
- Send a detailed message via Telegram describing what was done in the cycle and the metric comparison with the previously deployed model.

### Claude's Discretion
- Code architecture and error handling within the bash script (or python orchestrator if chosen).
- Formatting of the Telegram notification message (provided it contains the required detailed data).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

No external specs — requirements fully captured in decisions above.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `Neuronova/run_all_models.sh`: Current model training script.
- Telegram Bot (Phase 16): Used for remote notification delivery.
- `experiment_veil_test1_walkforward.py`: Script to verify walk-forward profitability > 65%.
- `run_eth_models_backtest.py` / `backtest_tp_sl.py`: Institutional-grade backtest engines.

### Established Patterns
- Local-only execution path established (Phase 1).
- Training loop prints informative headers (e.g. `=== STARTING GPU-OPTIMIZED TRAINING CASCADE ===`).

### Integration Points
- Fetches data and features (likely via Python feature engineering scripts).
- Evaluates backtests using existing engine.
- Sends telegram messages using the existing bot infrastructure.

</code_context>

<specifics>
## Specific Ideas

- From the user regarding deployment criteria buffer: "PF > 2.50 full cycle — not 2.0, because live trading adds 0.3-0.5 PF of friction."
- Regarding overfitting: "If pre-2024 is 5.0 and post-2024 is 1.8, the model learned one specific regime and will fail when that regime returns. Maximum acceptable ratio is 1.5x."

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 20-create-master-pipeline-orchestration-script-with-toggleable-components*
*Context gathered: 2026-06-06*
