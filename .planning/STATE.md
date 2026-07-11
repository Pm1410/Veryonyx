---
gsd_state_version: 1.0
milestone: v2.0
milestone_name: signal-rebuild
status: planning
stopped_at: Project reinitialized after audit
last_updated: "2026-07-11T08:00:00Z"
last_activity: 2026-07-11 -- Deep forensic audit completed, project reinitialized
progress:
  total_phases: 7
  completed_phases: 0
  total_plans: 0
  completed_plans: 0
  percent: 0
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-07-11)

**Core value:** Achieve consistent, friction-surviving positive returns with verified OOF directional accuracy >52% on all traded symbols.
**Current focus:** Phase 1 — Label-Backtest Alignment & Diagnostic Infrastructure

## Current Position

Phase: 1 (Label-Backtest Alignment & Diagnostic Infrastructure) — PENDING
Plan: Not yet created
Status: Awaiting `/gsd-plan-phase 1`
Last activity: 2026-07-11 -- Deep forensic audit completed, project reinitialized

Progress: [░░░░░░░░░░] 0%

## Audit Summary (2026-07-11)

The v1 pipeline was found to be structurally broken:

| Finding | Severity |
|---------|----------|
| All models 45-47% directional accuracy (sub-random) | **CRITICAL** |
| Backtester requires 83%+ win rate (unachievable) | **CRITICAL** |
| Labels don't match backtest parameters | **HIGH** |
| Embargo < label horizon (leakage) | **HIGH** |
| Dead models in ensemble (Dreamer, HMM, Darwin) | **MEDIUM** |
| 18-month cutoff abandoned | **MEDIUM** |

Full audit: `brain/28d311c1.../neuronova_deep_audit.md`

## Accumulated Context

### Decisions

- 2026-07-11: Archived v1 planning, restarted from audit findings
- 2026-07-11: Signal-first rebuild — fix predictions before optimizing execution
- 2026-07-11: Mandatory >52% OOF directional accuracy gate for all submodels
- 2026-07-11: Label-backtest alignment is Phase 1 priority

### Roadmap Evolution

- v2.0 roadmap created with 7 phases focused on signal rebuild
- v1 22-phase roadmap archived to `.planning/archive/v1_pre_audit/`

### Pending Todos

- Run `/gsd-plan-phase 1` to start Phase 1 execution

### Blockers/Concerns

- Need to decide symmetric vs TP-favoring R:R before Phase 1 execution
- `run_all_models.sh` is currently running (3+ hours) — may need to wait for completion or kill

## Deferred Items

- RL execution layer (Dreamer/Darwin) — premature until signal is fixed
- Advanced alpha (on-chain, sentiment) — Phase 3

## Session Continuity

Last session: 2026-07-11T08:00:00Z
Stopped at: Project reinitialized after audit
Resume with: `/gsd-plan-phase 1`
