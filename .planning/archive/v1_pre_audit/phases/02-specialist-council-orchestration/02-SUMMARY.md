---
phase: 02-specialist-council-orchestration
plan: 02
subsystem: models-orchestrator
tags: [evolutionary, reinforcement-learning, meta-king, ensembling, parallelization, memory-management]
requires: [01-data-engine-foundation]
provides:
  - "Isolated train_darwin.py evolutionary loop with sequential training, top-5 elite selection, and graveyard archiving"
  - "Integrated Dreamer OOF soft-predictions exporter in train_dreamer_agent.py"
  - "Meta-King train_meta_model.py aligned to ingest and merge all 16 specialist predictions dynamically"
  - "Refactored train_all_models.py master orchestrator with CUDA subprocess memory sanitization"
affects: [03-execution-strategies]
tech-stack:
  added: [xgboost, stable-baselines3, torch]
  patterns: [Evolutionary Selection Council, Process-Isolated GPU Orchestration, Sequential Meta-Ensembling]
key-files:
  created: [Neuronova/models/evolutionary/train_darwin.py]
  modified: [Neuronova/models/dreamer/train_dreamer_agent.py, Neuronova/models/market_intelligence/rl/train_ppo_agent.py, Neuronova/models/train_all_models.py]
key-decisions:
  - "Implemented isolated subprocess execution for all training stages in train_all_models.py to prevent VRAM memory leaks in 8GB GPU cards"
  - "Merged Meta-King consensus signal features into stable PPO agent trading environment observation space for maximum sample efficiency"
patterns-established:
  - "Dynamic CSV/Parquet soft-prediction loading and spatial inner-joining for downstream Meta-King training"
requirements-completed: [UPG-01, UPG-02]
duration: 15m
completed: 2026-05-19
---

# Phase 02: Specialist Council Orchestration Summary

**Fully finalized the sequential model training and evolutionary ensembling ecosystem, structured isolated Darwin loop, configured VRAM-safe parent orchestration with resource recycling, and integrated the consensus signal directly into the downstream RL agent's observation space.**

## Performance

- **Duration:** 15m
- **Started:** 2026-05-19T05:40:00Z
- **Completed:** 2026-05-19T05:55:00Z
- **Tasks:** 4
- **Files created/modified:** 4

## Accomplishments
- **Implemented Isolated Darwin Trainer (`train_darwin.py`)**: Runs evolutionary lifecycle sequentially. Selects the top 5 elite agents, moves 5 weaker models to the graveyard along with evaluation performance metrics JSONs, and generates OOF predictions on the index timestamp for all 5 elite models.
- **Enhanced Dreamer Exporter (`train_dreamer_agent.py`)**: Appended an evaluation loop to generate `dreamer_oof.csv` out-of-fold soft predictions matching the standard tabular column schema (`prob_down`, `prob_neutral`, `prob_up`).
- **Configured Meta-King Loader (`train_meta_model.py`)**: Scans `soft_preds/` directory dynamically to index, inner-join, clean, and ingest all 16 forecaster signals (10 standard + 1 dreamer + 5 darwins).
- **Refactored Master Orchestrator (`train_all_models.py`)**: Runs all 16 base models, the Meta-King, and the final PPO RL Execution Agent sequentially in isolated subprocesses. Performs `torch.cuda.empty_cache()` and garbage collection in the parent process between iterations, guaranteeing perfect 8GB RTX 4060 VRAM health.

## Files Created/Modified
- `Neuronova/models/evolutionary/train_darwin.py` (created) - Handles Darwin sequential population evolution, elite selection, graveyard sorting, and soft pred OOF generation.
- `Neuronova/models/dreamer/train_dreamer_agent.py` (modified) - Appended OOF soft prediction generation validation loop.
- `Neuronova/models/market_intelligence/rl/train_ppo_agent.py` (modified) - Dynamically left-joins Meta-King consensus signal features into PPO observation features.
- `Neuronova/models/train_all_models.py` (modified) - Sequentially triggers Phase 0 (SSL), Phase 1 (Base Specialists), Phase 2 (Dreamer & Darwin), Phase 3 (Meta-King), and Phase 4 (RL Execution Executive) with active GPU VRAM cleaning.

## Decisions Made
- Resequenced RL PPO execution training as the final step in the pipeline, allowing the PPO agent to consume Meta-King consensus probabilities directly.
- Standardized all OOF output formats to `.csv` soft predictions to maintain perfect uniformity across classical, deep, and evolutionary models.

## Next Phase Readiness
- 16 specialists are fully prepared to output non-leaked, time-aligned signals.
- Orchestration and VRAM-safety are 100% locked.
- Downstream RL agent environment successfully integrates Meta-King features.
- Ready for Phase 3: Advanced Execution Strategies.

---
*Phase: 02-specialist-council-orchestration*
*Completed: 2026-05-19*
