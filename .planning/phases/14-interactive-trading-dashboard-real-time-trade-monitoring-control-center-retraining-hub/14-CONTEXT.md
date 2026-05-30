# Phase 14: Interactive Trading Dashboard — Context

**Gathered:** 2026-05-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Build a self-contained web dashboard that is the **single operational interface** for the entire Neuronova trading system. It replaces the terminal for day-to-day operation: monitoring live positions across 3 symbols (BTC/ETH/SOL), viewing trade history, triggering start/stop/retrain actions, and watching training progress stream live — all without opening a terminal.

The deliverable is:
1. A **FastAPI backend** that reads live state files and streams updates over WebSocket
2. A **single HTML/JS frontend** with glassmorphism dark design, served by FastAPI
3. A **process manager layer** within the backend that can spawn/kill runner processes and training scripts, piping their stdout into the WebSocket stream
</domain>

<decisions>
## Implementation Decisions

### A — Dashboard Layout
- **D-01:** Single unified page — no tabs, no navigation. Everything visible on one scroll.
- **D-02:** Layout zones (top → bottom):
  - **Hero row:** 3 symbol cards (BTC/ETH/SOL) — each shows direction, entry price, current PnL %, TP/SL bars, hours held. Pulsing green/red border when position is live.
  - **KPI bar:** Profit Factor | Win Rate | R:R | Weekly PnL | Circuit Breaker status — updates in real-time.
  - **Equity curve panel:** Cumulative PnL chart (Chart.js line chart), animated as new trades come in.
  - **Trade history table:** Filterable/sortable — all closed trades from monthly CSVs, 14 fields visible.
  - **Control & Retrain panel:** Full operational controls (see C decisions below).
  - **Live log panel:** Terminal-style streaming output from runners and training scripts.

### B — Live Data Backend
- **D-03:** FastAPI backend (`dashboard/server.py`) with:
  - REST endpoints: `GET /api/state` (initial page load), `GET /api/trades/{symbol}`, `GET /api/kpis`
  - **WebSocket endpoint** `WS /ws` — server pushes position updates every 2 seconds by polling `data/live_temp/{symbol}/active_position.json` and reading monthly CSV tails
  - Circuit breaker state read from `CircuitBreaker` class (or its state file)
- **D-04:** Frontend connects on page load via native `WebSocket` API (no external libs). JSON messages have `type` field: `position_update`, `trade_closed`, `log_line`, `training_progress`.
- **D-05:** Backend reads these files directly (no DB needed):
  - `Neuronova/data/live_temp/{symbol}/active_position.json` — live position
  - `Neuronova/logs/paper_trades/{symbol}_{YYYY-MM}.csv` — closed trades
  - `Neuronova/logs/paper_trades/heartbeat.json` (if exists) — bot heartbeat timestamp

### C — Control Actions (Terminal Replacement)
- **D-06:** Per-symbol controls:
  - **Start Trading** — spawns `python3 Neuronova/execution/bybit_paper_runner.py --symbol {SYMBOL}` as subprocess
  - **Stop Trading** — sends SIGTERM to the runner process (graceful shutdown)
  - **Pause** — backend sets a pause flag file that the runner respects (or SIGSTOP/SIGCONT)
  - Symbol status indicator: `● LIVE` / `○ STOPPED` / `⚠ PAUSED` / `⚡ CIRCUIT BREAK`
- **D-07:** Retrain controls (all trigger subprocess spawns):
  - **Retrain All** — runs full pipeline (all specialists → meta king) sequentially
  - **Retrain Meta-King only** — `python3 Neuronova/models/train_meta_model.py`
  - **Retrain individual specialist** — dropdown of specialist names, spawns their train script
  - **Training progress:** Shows a progress bar + estimated time from the stdout stream
- **D-08:** Live log panel — a dark `<pre>` element with `overflow-y: auto` that streams stdout from whichever process is running (runner or trainer). User can switch between "BTC runner log", "ETH runner log", "SOL runner log", "Training log" via tabs at the top of the log panel.
- **D-09:** No terminal needed after launch. The dashboard's backend (`uvicorn dashboard.server:app`) is the only process the user starts manually.

### D — Visual Design System
- **D-10:** Color palette:
  - Base: `#0a0e1a` (deep navy-black)
  - Surface: `rgba(255,255,255,0.04)` with `backdrop-filter: blur(12px)` (glassmorphism cards)
  - Border: `rgba(255,255,255,0.08)`
  - Accent primary: `#00f5d4` (neon cyan — signals, active states)
  - Accent profit: `#00e676` (neon green — PnL positive)
  - Accent loss: `#ff1744` (neon red — PnL negative)
  - Text primary: `#e8eaf6`
  - Text muted: `rgba(232,234,246,0.5)`
- **D-11:** Typography: `Inter` (Google Fonts) — numbers in `JetBrains Mono` for price/PnL readability
- **D-12:** Card effects:
  - Frosted glass: `background: rgba(255,255,255,0.04); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.08)`
  - Live position card: animated `box-shadow` pulse in profit/loss color
  - Hover: `translateY(-2px)` + slight glow intensification
- **D-13:** Animated elements:
  - Equity curve: Chart.js with smooth animation on new data point append
  - PnL percentage: CSS counter animation when value changes
  - Log panel: auto-scroll with smooth behavior
  - Circuit breaker: red pulsing warning banner when triggered
- **D-14:** Layout: CSS Grid + Flexbox. Responsive down to 1280px width (laptop screen). No TailwindCSS — pure CSS variables for the design system.

### Agent's Discretion
- Exact Chart.js configuration (chart type variants, axis formatting) — agent decides
- WebSocket reconnect logic (exponential backoff) — agent implements best practice
- Favicon and page title — agent picks something fitting ("Neuronova Command")
- KPI thresholds for color coding (e.g., PF > 1.1 → green, < 0.95 → red) — use values from Phase 11 roadmap

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Live Trading State Files
- `Neuronova/data/live_temp/{symbol}/active_position.json` — live position dict (keys: timestamp, symbol, direction, entry_price, tp_set, sl_set, hours_in_trade, confidence, regime, size, backtest_expected_pnl)
- `Neuronova/logs/paper_trades/{symbol}_{YYYY-MM}.csv` — 14+4 field trade log (see paper_trade_logger.py for schema)

### Execution Layer
- `Neuronova/execution/bybit_paper_runner.py` — the canonical runner; understand its CLI args (`--symbol`, `--interval`) and startup/shutdown behavior
- `Neuronova/execution/circuit_breaker.py` — CircuitBreaker class; `.status()` returns `{recent_loss_streak, weekly_pnl, trading_paused}`
- `Neuronova/utils/paper_trade_logger.py` — `TRADE_LOG_FIELDS` schema (18 fields including cumulative analytics)

### Training Scripts
- `Neuronova/models/train_all_models.py` — full pipeline retrain entry point
- `Neuronova/models/train_meta_model.py` — Meta-King only retrain
- `Neuronova/models/classical_ml/train_lgbm.py` — individual specialist example

### Phase Goals
- `.planning/ROADMAP.md` Phase 11 — defines KPI thresholds (PF > 1.22 baseline, pause < 0.90; WR 51% baseline, pause < 42%; circuit breaker: 7 consecutive losses, -8% weekly drawdown)
- `.planning/ROADMAP.md` Phase 13 — defines performance target: inference < 5s from candle-close to order-placed

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `CircuitBreaker.status()` — returns dict with `recent_loss_streak`, `weekly_pnl`, `trading_paused`; dashboard backend calls this directly
- `TRADE_LOG_FIELDS` from `paper_trade_logger.py` — exact field order for CSV parsing in the backend
- `active_position.json` structure — already has all 14 fields needed for the position card

### Established Patterns
- Runner uses `--symbol` CLI arg — backend subprocess call must pass symbol correctly
- 3 runners run in parallel (BTC, ETH, SOL) — backend must manage 3 independent subprocess handles
- Candle closes every 15m — UI data staleness of 2s is imperceptible; WebSocket push every 2s is sufficient
- Monthly CSV filenames: `{SYMBOL}_{YYYY-MM}.csv` — backend must construct path dynamically by current month

### Integration Points
- Backend lives in new `dashboard/` directory at project root
- Backend imports `CircuitBreaker` from `Neuronova.execution.circuit_breaker` directly
- Frontend is `dashboard/static/index.html` served by FastAPI's `StaticFiles`
- New `dashboard/server.py` is the only new Python file required (plus `dashboard/process_manager.py` for subprocess handling)
- No changes required to any existing runner or training scripts

</code_context>

<specifics>
## Specific Ideas

- **Aesthetic reference:** Bloomberg Terminal meets Bybit Pro — dark, data-dense, professional. Not playful.
- **Log panel tabs:** "BTC", "ETH", "SOL", "Training" — styled like terminal tabs. Active tab has neon cyan underline.
- **Symbol card pulse:** When a position is live, the card border pulses in the P&L color (green if profitable, red if in loss). Pulse stops when flat (no position).
- **Retrain progress:** When training is running, show a progress bar that fills based on detected log patterns (e.g., "Fold 1/4 complete" → 25% fill). If no pattern, show an indeterminate spinner.
- **Circuit breaker banner:** Full-width red banner at top when any symbol hits circuit breaker. Says "⚠ CIRCUIT BREAKER ACTIVE — BTC trading paused (7 consecutive losses)".
- **KPI color coding:** Use Phase 11 thresholds — PF < 0.90 → red warning, 0.90-1.10 → amber, > 1.10 → green. Win rate < 42% → red.

</specifics>

<deferred>
## Deferred Ideas

- **Mobile app / responsive below 1280px** — future phase; laptop screen is sufficient for operation
- **Email/Telegram alerts** when circuit breaker fires — future phase (notification system)
- **Historical backtesting from the UI** — separate concern from live monitoring
- **Multi-account support** — single Bybit demo account is in scope

</deferred>

---

*Phase: 14-interactive-trading-dashboard*
*Context gathered: 2026-05-30*
