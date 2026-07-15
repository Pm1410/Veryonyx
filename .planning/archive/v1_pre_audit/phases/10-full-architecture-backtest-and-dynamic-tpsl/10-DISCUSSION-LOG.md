# Phase 10: Full Architecture Backtest and Dynamic TPSL - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-25
**Phase:** 10-full-architecture-backtest-and-dynamic-tpsl
**Areas discussed:** Backtest Approach, TP/SL Framework, Metrics

---

## Backtest Approach

| Option | Description | Selected |
|--------|-------------|----------|
| Approach A | Offline Backtest using pre-generated OOF predictions on 10% slice | ✓ |
| Approach B | Walk-Forward with Full Retraining (slower, 4-8 hours) | |

**User's choice:** Approach A recommended first.
**Notes:** If Approach A passes, then run Approach B. Paper trade only if both pass.

---

## Dynamic TP/SL Framework

| Option | Description | Selected |
|--------|-------------|----------|
| Static TP/SL | Static percentages (e.g., 1.5% TP, 0.5% SL) | |
| 4-Layer Dynamic | Layer 1 (ATR), Layer 2 (Structure), Layer 3 (R:R Gate), Layer 4 (Sweep) | ✓ |

**User's choice:** 4-Layer Dynamic TP/SL
**Notes:** The R:R gate (min_rr=2.0) is the most impactful change to filter marginal trades after fees.

---

## the agent's Discretion

- Code architecture and precise location of the new `full_architecture_backtest.py` script.
- Exact pandas operations for generating the breakdown dataframes.

## Deferred Ideas

None — discussion stayed within phase scope.
