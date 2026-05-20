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

---
*Last updated: 2026-05-20 after Phase 6 completion*

