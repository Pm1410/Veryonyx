# Phase 13: Low-Latency Inference & Execution Engine - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-30
**Phase:** 13-Low-Latency Inference & Execution Engine
**Areas discussed:** Multi-Fold King, Candle Context Depth, Specialist Weighting, Parallel Inference

---

## A. Multi-Fold Meta-King Ensemble

| Option | Description | Selected |
|--------|-------------|----------|
| Single fold (king_fold_0.pkl) | Current state — fast, already wired | |
| All 4 folds averaged | Load all 4 folds, average predict_proba() — ~30ms extra | ✓ |

**User's choice:** All 4 folds averaged — "if multi fold gives better signal while the latency doesn't affect that much then go on"
**Notes:** 4 folds confirmed on disk for both BTCUSDT and SOLUSDT. SpecialistCouncil must expose `meta_king_folds: list` instead of single `meta_king`.

---

## B. Candle Context Depth

| Option | Description | Selected |
|--------|-------------|----------|
| Current candle only | Status quo | |
| Gap + momentum (prev vs current) | `candle_gap_pct`, `candle_body_pct`, `candle_direction` | ✓ |
| Prev regime snapshot | `prev_latent_regime`, `prev_transition_prob` | ✓ |
| Pass as separate context tensor | Changes safe_predict() signature | |
| Append to feature row | Enriches `df_features.iloc[-1]` before fan-out — zero interface changes | ✓ |
| SSL handles regime implicitly | Rely on embeddings alone, no explicit HMM scalars | |
| Explicit HMM scalars + SSL | Belt and suspenders — both embeddings AND explicit scalars | ✓ |

**User's choice:** "I want that models can have context that what is going on, regime, trend, and everything so that they can take better decisions." Full enrichment: gap, body, direction, prev_direction, prev_regime, prev_transition_prob — all appended to the feature row. Explicit HMM scalars kept alongside SSL embeddings.
**Notes:** Agent decided B2=append to feature row (zero interface change, every specialist + King gets context automatically). Agent decided B3=yes explicit scalars (belt and suspenders for max signal). User confirmed: "do which is best for the bot, I want max performance."

---

## C. Specialist Confidence Weighting

| Option | Description | Selected |
|--------|-------------|----------|
| External online reweighting | Track live accuracy, adjust soft-pred weights per cycle | |
| Meta-King handles internally | Trust Meta-King's trained internal weighting | ✓ |

**User's choice:** "Meta-King internally trained on combined data of all the models so he knows to give which model how much weight. So do not worry."
**Notes:** No external reweighting. Meta-King's OOF-trained weighting is authoritative.

---

## D. Parallel Specialist Inference

| Option | Description | Selected |
|--------|-------------|----------|
| Sequential (current) | Simple, predictable, ~3-5s per candle | |
| ThreadPoolExecutor | Parallel fan-out, ~1s target, max_workers=6 | ✓ |

**User's choice:** "use threadpool"
**Notes:** `max_workers=6` balances parallelism vs GIL contention. PyTorch deep models release GIL for tensor ops so they benefit most. Failures per-future still impute neutral [0.33, 0.34, 0.33].

---

## Agent's Discretion

- ThreadPool shutdown handling on KeyboardInterrupt
- Console log format for per-candle timing
- Single-symbol vs multi-symbol scope for Phase 13 (deferred multi-symbol to future phase)

## Deferred Ideas

- **Online specialist performance tracking** — weighting by live accuracy. Deferred: Meta-King handles this internally.
- **Multi-symbol parallel execution** — BTCUSDT + SOLUSDT simultaneously. Both fold sets exist but deferred to future phase.
- **WebSocket feed** — sub-second candle detection. Deferred: REST + 10s buffer is sufficient for 15m cadence.
