---
phase: 5
phase_name: "ultimate-world-model"
project: "Neuronova"
generated: "2026-05-18T10:49:50Z"
counts:
  decisions: 2
  lessons: 1
  patterns: 1
  surprises: 1
missing_artifacts: []
---

# Phase 05 Learnings: ultimate-world-model

## Decisions

### Upgraded 3D One-Hot Action GRUCell
Decided to scale the transition recurrent cell input dimension to 131 (`latent_dim + 3`) to support discrete Buy, Sell, and Hold actions directly as part of the dynamic state transition projections.

**Rationale:** Support 3D categorical actions cleanly without arbitrary single-dimensional scaling distortions.
**Source:** 05-PLAN.md

### Segmented Checkpoint Storage
Decided to save RSSM weights to symbol-and-timeframe specific weights paths `models/trained/world_model/{symbol}_{timeframe}_world_model.pth`.

**Rationale:** Avoid collision and state corruption when simulating trajectories across BTC, ETH, and SOL concurrently.
**Source:** 05-SUMMARY.md

---

## Lessons

### Sequenced Multi-Symbol Model Training
Sequentially executing training sweeps with explicit PyTorch memory freeing prevents local VRAM leakage or RTX 4060 memory overflows.

**Context:** Multi-symbol neural transition models trained concurrently can cause massive GPU out-of-memory errors on 8GB VRAM cards.
**Source:** 05-SUMMARY.md

---

## Patterns

### Dynamic Project Root Resolution
Using `__file__` based relative directory calculation instead of absolute system path strings to resolve training directories.

**When to use:** Whenever scripts require accessing local data or trained weights across diverse OS hosts (Linux/Windows).
**Source:** 05-PLAN.md

---

## Surprises

### High-Dimension State Latent Convergence
Simulated trajectory rollouts using high-dimension 128D neural states coupled with discrete actions converged smoothly without transition explosions or loss divergence.

**Impact:** Generated highly coherent synthetic trade trajectories perfectly suited for offline Actor-Critic training.
**Source:** 05-UAT.md
