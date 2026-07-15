# Phase 14 — Discussion Log

**Date:** 2026-05-30
**Phase:** 14 — Interactive Trading Dashboard

---

## Areas Discussed

### Area A — Dashboard Layout
**Question:** Single unified view vs. tabbed sections? What's above the fold?
**User response:** "do which looks more attractive and professional with best performance"
**Decision (agent discretion):** Single unified page. Hero row of 3 symbol cards, then KPI bar, equity curve, trade history table, control panel, live log panel — all in one scroll.

---

### Area B — Live Data Feed
**Question:** How does the UI get real-time updates from the 3 running runners?
**Options presented:** File polling (simple), FastAPI + WebSocket (best performance), SSE (middle ground)
**User response:** "do which looks more attractive and professional with best performance"
**Decision (agent discretion):** FastAPI + WebSocket. Backend polls `active_position.json` and CSV files every 2s, pushes typed JSON messages over WebSocket. Native browser WebSocket API on frontend.

---

### Area C — Control Actions
**Question:** Start/stop/pause per symbol, trigger retrains — what level of control granularity?
**User response:** "i want every control there with progress of training and all so that i dont have to open terminal again"
**Decision:** Full terminal replacement:
- Per-symbol: Start, Stop, Pause buttons; status indicator
- Retrain All, Retrain Meta-King, Retrain individual specialist (dropdown)
- Live streaming log panel with tabs (BTC / ETH / SOL / Training)
- Training progress bar from stdout parsing

---

### Area D — Visual Style
**Question:** Dark terminal aesthetic vs. glassmorphism vs. something else?
**User response:** "do which looks professional and very attractive"
**Decision (agent discretion):** Dark glassmorphism. `#0a0e1a` base, frosted glass cards, neon cyan/green/red accents, Inter + JetBrains Mono typography, animated equity curve, pulsing position cards.

---

## Deferred Ideas

- Mobile/responsive below 1280px — future phase
- Telegram/email alerts — future notification phase
- Multi-account support — out of scope for v1

---

*Discussion completed: 2026-05-30*
