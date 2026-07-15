# Phase 12: Live Feature Extraction Pipeline - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-25
**Phase:** 12-live-feature-extraction-pipeline
**Areas discussed:** VRAM Constraints & Model Loading, State Management & Latency, Resilience to Missing Features

---

## VRAM Constraints & Model Loading

| Option | Description | Selected |
|--------|-------------|----------|
| 1 | Keep in system RAM and swap to GPU one-by-one | |
| 2 | Run all inference on CPU | ✓ |

**User's choice:** For inference at batch size 1, CPU is the right call. GPU overhead makes it slower.
**Notes:** Load all 10 specialists and the Meta-King into system RAM once at startup using `map_location="cpu"`. At batch size 1, CPU inference takes ~200-300ms total, fitting easily in the 15-minute window and avoiding the 8GB VRAM limit.

---

## State Management & Latency

| Option | Description | Selected |
|--------|-------------|----------|
| 1 | Rebuild all TA features from scratch statelessly | ✓ |
| 2 | Maintain a running stateful dataframe in memory | |

**User's choice:** Fetch 200 candles from CCXT every 15 minutes and rebuild all features from scratch.
**Notes:** Stateless rebuild avoids silent failure modes (bad candle, network hiccup) corrupting downstream state. For sequential models (LSTM, TFT), slice the last N rows from the rebuilt dataframe.

---

## Resilience to Missing Features

| Option | Description | Selected |
|--------|-------------|----------|
| 1 | Abort the entire candle's trade | |
| 2 | Impute a neutral prediction | ✓ |

**User's choice:** Impute `[0.33, 0.34, 0.33]` neutral, never abort unless too many fail.
**Notes:** Meta-King was trained on 10 specialist outputs; missing columns crash the pipeline. Impute neutral for up to 3 failed specialists. If >3 fail, skip the candle.

---

## the agent's Discretion

Code architecture for `build_live_feature_row` and `get_specialist_predictions`, exact placement of the `SpecialistCouncil` class and its integration into `bybit_paper_runner.py`.

## Deferred Ideas

None
