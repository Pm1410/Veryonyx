# Phase 5: Ultimate World Model - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-18
**Phase:** 05-Ultimate-World-Model
**Areas discussed:** Environment Pathing & System Portability, Latent Space Dimension Alignment, Action Representation, VRAM-Safe Joint Training Approach

---

## Environment Pathing & System Portability

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Implement dynamic relative pathing via relative path crawler relative to `__file__`, eliminating hardcoded directories entirely. | ✓ |
| Option B | Extract the working directory from a `.env` file or environment variables. | |
| Option C | Hardcode the target Linux path directly. | |

**User's choice:** Option A
**Notes:** Dynamic paths ensure perfect cross-platform support and clean local workspace execution.

---

## Latent Space Dimension Alignment

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Scale up `WorldModel` and the policy/value network to receive and project the full 128D representation to preserve maximum features. | ✓ |
| Option B | Compress the 128D representations into 22D/32D before entering RSSM using a down-projection layer. | |

**User's choice:** Option A
**Notes:** Directly processing the 128D representation ensures zero feature-loss and captures the complete market signal from SSL.

---

## Action Representation

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Encode discrete actions as a 3-dimensional one-hot vector before concatenation. | ✓ |
| Option B | Maintain the action as a single-channel continuous scalar float. | |

**User's choice:** Option A
**Notes:** Prevents incorrect ordinal scale interpretation by the neural networks and provides highly distinct trade pathways.

---

## VRAM-Safe Joint Training Approach

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Frozen Sequential Training. Train RSSM first, freeze weights, cache latent rollouts, and train Actor-Critic PPO on cached trajectories. | ✓ |
| Option B | Train end-to-end concurrently using AMP and memory checkpointing. | |

**User's choice:** Option A
**Notes:** Fits perfectly within local 8GB RTX 4060 limits and provides reproducible, fast training loops.
