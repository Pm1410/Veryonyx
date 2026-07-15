# Phase 6 Plan: 3 Ultimate Darwin Agents

## Goal
Implement a resource-efficient Darwinian feedback loop that maintains exactly 10 active Reinforcement Learning agents, preserving top 5 elites as-is (without retraining) to save GPU memory and VRAM, retiring bottom 5 weak ones, and adaptively regenerating 5 new agents centered on elite traits and shifted away from graveyard traits.

## Tasks
- [x] Initialize baseline population in `model_registry.json` to exactly 10 active agents (taking `dreamer_000001` through `dreamer_000010`)
- [x] Implement `generate_darwin_feedback_config` inside `seed_agent_generator.py` to extract parameters from elites/graveyard and shift new genes away from graveyard means
- [x] Refactor `generate_next_uid` in `population_manager.py` to support endless sequential UIDs and avoid key collisions
- [x] Update `add_new_agents` in `population_manager.py` to dynamically generate configurations using the new adaptive selector
- [x] Refactor `run_darwin_evolution` in `train_darwin.py` to load active population, train newly added agents sequentially (preventing GPU OOM), sequentially evaluate all 10 active candidates, and save rankings
- [x] Validate adaptive parameter mutation math and script execution integrity

## Threat Model (Dimension 5 Security)
- **Hyperparameter Degeneracy**: Enforce strict continuous parameter boundary clipping during mutation to prevent learning rate or stop-loss explosion.
- **Resource Starvation / GPU OOM**: Sequential training and evaluation execution paired with systematic PyTorch CUDA cache clearing protects RTX 4060 8GB VRAM limits.
