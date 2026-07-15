# Phase 02: Specialist Council Orchestration - Discussion Log

**Date:** 2026-05-19
**Participants:** prateek (Visionary), Antigravity (Builder)

## Areas Discussed

### 1. Specialist Model Council & Darwin Evolutionary Loop
- **Context:** The user clarified that 10 base tabular/deep models + 1 Dreamer latent-transition model + 5 active Darwin evolutionary models will give signal forecasts directly to the Meta-King. The RL Actor then executes trades based on that consolidated consensus.
- **Decisions:**
  - Darwin will be built into a completely isolated script (`train_darwin.py`).
  - Darwin will train **10 custom models** internally and evaluate them on validation data, selecting only the **top 5** to output soft predictions to the OOF folder. The remaining 5 models are sent to a "graveyard" folder so Darwin can track which model architectures/parameters are helpful vs unhelpful over time.
  - Dreamer and all 5 active Darwin models will generate Out-Of-Fold (OOF) soft predictions directly to `data/processed/{symbol}/{interval}/soft_preds/` to ensure the Meta-King has the full 16-specialist dataset.

### 2. GPU Memory and Process Isolation
- **Context:** Deciding resource allocation policies for training the 16 base specialists on local RTX 4060 hardware.
- **Decisions:**
  - Enforce full process isolation inside `train_all_models.py` by launching base model scripts sequentially in separate clean system subprocesses.
  - Trigger PyTorch CUDA cache clearing and GC sweeps between model training sweeps.
  - Do NOT cap model GPU memory usage to 4GB. Since base models run sequentially (one-at-a-time), each script is free to leverage the entire 8GB VRAM pool to maximize speed and batch sizes.

### 3. Downstream RL / Dreamer Actor state Format
- **Context:** Structuring how the Meta-King's synthesized signal consensus is fed to the downstream Execution Executive.
- **Decisions:**
  - Append the full 3-class consensus probability vector (`[prob_down, prob_neutral, prob_up]`) and indicators directly into the RL state features, leaving PPO's online policy optimization to learn the optimal trade decision boundary.

## Deferred Ideas
- None — all topics discussed align with the scoped deliverables of Phase 2.

---

*Log generated: 2026-05-19*
