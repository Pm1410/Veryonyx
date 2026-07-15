# Phase 5: Ultimate World Model - Context

**Gathered:** 2026-05-18
**Status:** Ready for planning

## Phase Boundary

Implement the Recurrent State Space Model (RSSM) and Actor-Critic architectures for the Dreamer World Model, dreaming up imagined trade trajectories to optimize sample efficiency.

## Implementation Decisions

### Environment Pathing & System Portability
- **D-01:** Implement dynamic relative pathing. Automatically resolve the project root using a relative path crawler relative to `__file__`, eliminating hardcoded directory swaps (specifically hardcoded Windows paths) entirely.

### Latent Space Dimension Alignment
- **D-02:** Scale up `WorldModel` and the policy/value network to receive and project the full 128-dimensional representation (output of SSL pretraining) to preserve maximum features and signal fidelity.

### Action Representation inside GRU Transition
- **D-03:** Encode discrete actions as a 3-dimensional one-hot vector before concatenation, and feed `latent_dim + 3` into the GRUCell.

### VRAM-Safe Joint Training Approach
- **D-04:** **Frozen Sequential Training.** Train the RSSM world model first, freeze its weights, cache all generated imagined trade trajectories (latent rollouts) to disk, and then train the PPO Actor-Critic agent on those cached representations. Extremely safe, highly reproducible, and fast under the RTX 4060 8GB VRAM limit.

### the agent's Discretion
- The agent has full flexibility to optimize hyperparameter learning rates, GRU/linear layer depths, and reward shaping coefficients to ensure training loss convergence and maximum cumulative reward.

## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Core Specifications
- `NEURONOVA_BLUEPRINT.md` §8.3 — Dreamer World Model + Actor architecture details.
- `Neuronova/config/dreamer_config.yaml` — World model, PPO, joint, and environment hyperparameters.

### Existing Code References
- `Neuronova/models/agi_adaptation/world_model.py` — Baseline GRUCell sequence encoder/decoder.
- `Neuronova/models/dreamer/dreamer_rl_agent.py` — Current PPO environment loop, fusion encoder state, and policy updates.

## Existing Code Insights

### Reusable Assets
- `MultiTFMultiSymbolEnv`: The Gymnasium environment designed to stream market price sequences.
- `SSLTransformerEncoder`: Load weights from `models/trained/ssl/` to extract 128D features.

### Established Patterns
- Sequence encoding using sequential `TensorDataset` and `DataLoader` batches.
- Reward shaping using `RewardShaper` combining alpha, beta, gamma, confidence weights, and trend continuation checks.

### Integration Points
- `models/dreamer/train_world_model.py` — Entry point to train the RSSM sequence model.
- `models/dreamer/train_dreamer_agent.py` — Entry point to train the Actor-Critic policy.

## Specific Ideas
- Focus on making the RSSM model extremely sample-efficient and robust by training it sequentially over historical indicators datasets, then dreaming up rollouts.

## Deferred Ideas
- None — discussion stayed within phase scope.

---

*Phase: 05-Ultimate-World-Model*
*Context gathered: 2026-05-18*
