# Phase 6: 3 ultimate darwin agents - Context

**Gathered:** 2026-05-20
**Status:** Ready for planning

<domain>
## Phase Boundary

This phase implements a self-improving, resource-efficient Darwinian feedback loop that maintains exactly 10 active Reinforcement Learning agents in the ecosystem. It establishes elite-preservation where the top 5 elite agents are preserved as-is without retraining, saving massive VRAM and computational cycles. The bottom 5 underperforming agents are retired to the graveyard, and 5 fresh agents are created using an adaptive parameter selection strategy that actively replicates traits from elite agents and avoids traits from graveyard agents.

</domain>

<decisions>
## Implementation Decisions

### Darwin Parameter Selection (Feedback Loop)
- **D-01 (Individual Profit Metric):** To ensure that agents individually create the most profit (so their signals are highly valuable for the Meta-King model and not garbage), the Darwin Score (fitness function) will prioritize individual net profit or risk-adjusted return (Profit Factor and net PnL).
- **D-02 (Adaptive Range Sampling):** The creation of the 5 new agents will follow an Adaptive Range Sampling strategy. For continuous hyperparameters (e.g., `lr`, `hold_penalty`, `tp_pct`, `sl_pct`, PPO `batch_size`), we will calculate the mean and standard deviation across all active/elite agents, sample new parameters within that "elite zone," and actively shift them away from ranges that match the parameters of graveyard agents.

### Active Population Size & Baseline
- **D-03 (Population Baseline Setup):** The initial active population will be cleaned up to exactly 10 active agents by taking the first 10 agents listed in `model_registry.json` (`dreamer_000001` through `dreamer_000010`) as active. The remaining 5 (`dreamer_000011` through `dreamer_000015`) will be deactivated/moved to the graveyard or disabled before the first evolutionary cycle starts, establishing a clean, uniform baseline of exactly 10 active agents.

### Agent Spawning & UID Naming
- **D-04 (UID Naming Convention):** New agents generated during the Darwin loop cycles to replace retired ones will use sequentially incremented IDs (e.g., `dreamer_000016`, `dreamer_000017`, etc.) to prevent overwriting graveyard folders and preserve a perfect historical audit trail.

### Antigravity's Discretion
- **Discretion-01:** Exact mathematical formulations for parameter shift and bounds (e.g., standard deviation multipliers, shift direction vectors, and bounds enforcement).
- **Discretion-02:** Evaluation parameters such as the maximum steps per episode and total episodes during sequential validation.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Evolutionary Engine Architecture
- [train_darwin.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/train_darwin.py) — The core Darwinian loop executing training, sequential evaluation, and elite/graveyard selection.
- [population_manager.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/population_manager.py) — Handles registry updating, loading the active population, pruning weak agents, and deactivating/retiring agents.
- [seed_agent_generator.py](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/seed_agent_generator.py) — Generates fresh and mutated configs for RL/Dreamer agents.
- [model_registry.json](file:///home/prateek/Code/personal/Veryonyx/Neuronova/models/evolutionary/model_registry.json) — The master database tracking IDs, scores, paths, and statuses of all agents in the population.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `seed_agent_generator.py`: Contains `generate_fresh_config` and `generate_mutated_config` which will be adapted to implement the elite-vs-graveyard adaptive range selection.
- `population_manager.py`: Contains `load_population` and `prune_weak_agents` which will be modified to maintain a strict limit of 10 active agents.

### Established Patterns
- **Sequential Evaluation**: Evaluating each candidate sequentially in `train_darwin.py` to prevent simultaneous GPU/VRAM pressure.
- **OOF Predictions**: Reusing `generate_rl_oof_preds` to output soft predictions for newly selected elites, feeding into the Meta-King dataset.

### Integration Points
- `train_darwin.py`'s `run_darwin_evolution` function: Integrates loading population, parallel worker training of the 5 new agents, sequential evaluation, and elite/graveyard management.

</code_context>

<specifics>
## Specific Ideas

- "We want agents that can individually create the most profit so their signals are valuable for the Meta-King model."
- "Take first 10 agents for baseline."

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope

</deferred>

---

*Phase: 6-3 ultimate darwin agents*
*Context gathered: 2026-05-20*
