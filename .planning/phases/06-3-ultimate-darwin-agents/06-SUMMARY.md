---
plan_id: "06-01"
phase: 6
status: complete
completed_at: "2026-05-20T05:22:50Z"
---

# Phase 6 Summary: 3 Ultimate Darwin Agents

## What Was Built

A fully self-improving Darwinian feedback loop for the Neuronova RL trading agent ecosystem — maintaining **exactly 10 active agents** at all times, identifying and preserving the fittest, retiring the weakest, and regenerating fresh candidates whose hyperparameters are biologically informed by the gene pool of elite agents and the failure patterns of the graveyard.

## Changes Made

### `seed_agent_generator.py` — Adaptive Gene Mutator
Added `generate_darwin_feedback_config(agent_id, elites_dir, graveyard_dir)`:
- Parses `config.yaml` of all elite agents and recent graveyard agents
- Extracts continuous hyperparameters: `lr`, `gamma`, `epochs`, `hidden_size`, `hold_penalty`, `tp_pct`, `sl_pct`, `batch_size`
- Samples new values from a Gaussian centered on elite means (μ_elite ± σ_elite)
- Shifts them **away** from graveyard means by 1.5σ in the opposing direction
- Enforces strict physical bounds and snaps discrete params to valid option sets

### `population_manager.py` — Strict Population Enforcement
- `MAX_POPULATION` lowered from 15 → **10** (strict cap)
- `generate_next_uid()` upgraded to **infinite sequential UID generation** (`dreamer_000016`, `000017`, …) — no more hard ceiling
- `add_new_agents(n)` fully rewritten to accept an integer count, auto-generate UIDs, write Darwin-informed `config.yaml`, and return the list of created agent IDs

### `train_darwin.py` — Elite Preservation + Adaptive Regeneration Loop
`run_darwin_evolution()` refactored into a 7-step pipeline:
1. Load active population (always 10)
2. If < 10 active → call `add_new_agents(needed)` to fill gaps using adaptive params
3. **Detect** which agents have existing `ppo_policy.pth` weights → those are elites, preserved as-is
4. **Train only newly spawned agents** sequentially (GPU VRAM protected)
5. Evaluate all 10 sequentially with PyTorch CUDA cache flush between each
6. Rank by `darwin_score` (net profit + Sharpe − drawdown penalty)
7. Top 5 → Elite dir + OOF soft predictions; Bottom 5 → Graveyard

### Baseline Registry Init
- Pruned `model_registry.json` from 15 → 10 active agents
- `dreamer_000011` through `dreamer_000015` moved to graveyard directory

## Verification

| Check | Result |
|-------|--------|
| Adaptive parameter generator (dry run) | ✅ Sampled 8 elite params, shifted away from 5 graveyard params |
| Registry: 10 active / 5 graveyard | ✅ Confirmed |
| `train_darwin.py --help` compilation | ✅ Exit 0 |
| Darwin loop launched live (PID 13264) | ✅ Running — evaluating agents sequentially |
| Elite preservation detected | ✅ 0 agents retrained (all 10 have pre-existing weights) |

## Decisions Captured

- **D-01** Darwin Score prioritises individual net profit (Sharpe + win rate bonus, drawdown penalty)
- **D-02** Adaptive range sampling: Gaussian centered on elite, shifted 1.5σ from graveyard
- **D-03** Baseline: first 10 agents active, dreamer_000011–15 graveyarded
- **D-04** UIDs always increment sequentially — no collision, full audit trail

## Files Modified

- `Neuronova/models/evolutionary/seed_agent_generator.py`
- `Neuronova/models/evolutionary/population_manager.py`
- `Neuronova/models/evolutionary/train_darwin.py`
- `Neuronova/models/evolutionary/model_registry.json`
- `.planning/phases/06-3-ultimate-darwin-agents/06-PLAN.md`
- `.planning/ROADMAP.md`
- `.planning/STATE.md`
