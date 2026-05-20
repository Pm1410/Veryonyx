# Phase 6: 3 ultimate darwin agents - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-20
**Phase:** 6-3 ultimate darwin agents
**Areas discussed:** Darwin Parameter Selection, Active Population Size & Baseline, Agent Spawning & UID Naming

---

## Darwin Parameter Selection

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Adaptive Range Sampling: sample continuous hyperparameters centered on elite agents and actively shift them away from graveyard ranges | ✓ |
| Option B | Parameter Penalty Scores: track bad traits and scale down their selection probability | |
| Option C | Custom mathematical proposal | |

**User's choice:** Option A. The user emphasized that we want agents that can individually create the most profit so their signals are valuable for the Meta-King model and not garbage.
**Notes:** The Darwin Score (fitness function) will prioritize individual net profit or risk-adjusted return (Profit Factor and net PnL).

---

## Active Population Size & Baseline

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Take the first 10 agents listed in `model_registry.json` as the initial active baseline population, and retire the remaining 5 to the graveyard. | ✓ |
| Option B | Run a dry-run evaluation on all 15 agents, rank them, and graveyard the bottom 5. | |

**User's choice:** Take the first 10 baseline active agents.
**Notes:** Initial registry will be pruned down so that `dreamer_000001` through `dreamer_000010` are the starting active population.

---

## Agent Spawning & UID Naming

| Option | Description | Selected |
|--------|-------------|----------|
| Option A | Use sequential incrementing UIDs (e.g. `dreamer_000016`, `dreamer_000017`, etc.) to keep a clean audit trail and prevent file overwrites. | ✓ |
| Option B | Reuse UIDs of graveyarded agents. | |

**User's choice:** Use sequential incrementing UIDs to preserve history and prevent overwriting graveyard directories.
**Notes:** Standard sequential incrementing ensures clean storage partitioning in `Neuronova/models/evolutionary/graveyard`.

---

## Antigravity's Discretion

- Exact mathematical formulations for parameter shift and bounds.
- Evaluation parameters such as the maximum steps per episode and total episodes during sequential validation.

## Deferred Ideas

None — discussion stayed within phase scope.
