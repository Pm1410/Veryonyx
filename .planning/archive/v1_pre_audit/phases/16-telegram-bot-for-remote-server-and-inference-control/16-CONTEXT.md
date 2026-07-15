# Phase 16: Telegram Bot for Remote Server and Inference Control - Context

**Gathered:** 2026-06-01
**Status:** Ready for planning

<domain>
## Phase Boundary

Build a Telegram bot interface to remotely monitor the trading server's status, live positions, and trigger start/stop commands for the inference/paper trading runner. Excludes training and testing controls. The bot should function as a standalone background process that interfaces with the server.

</domain>

<decisions>
## Implementation Decisions

### Bot Architecture
- **D-01:** Implement the Telegram bot as a standalone new background process (`telegram_bot.py`), rather than embedding it into the FastAPI server. This is necessary because the dashboard is not currently running on the server.

### Access Control
- **D-02:** Hardcode the specific Telegram User ID to strictly restrict command access. The bot should only process commands originating from this specific user.

### Command Interface
- **D-03:** Utilize an interactive inline keyboard menu with buttons for quick navigation and command execution, instead of relying purely on text-based commands.

### Notification Behavior
- **D-04:** Implement proactive notifications to alert the user when a trade is executed and when the server is stopped, ensuring real-time awareness without requiring active polling.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Live Trading State Files
- `Neuronova/data/live_temp/{symbol}/active_position.json` — live position dict for monitoring open positions and trade status.
- `Neuronova/logs/paper_trades/{symbol}_{YYYY-MM}.csv` — closed trades log for notifying recent trade executions.

### Execution Layer
- `Neuronova/execution/bybit_paper_runner.py` — the canonical runner that the Telegram bot will need to start or stop via subprocess/signals.

### Dashboard/Process Management (for structural patterns)
- `dashboard/process_manager.py` — references for how runner subprocesses are managed, started, and stopped currently.
- `dashboard/server.py` — existing backend patterns for reading logs and position data.

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `CircuitBreaker.status()` — Can be used by the bot to report if trading is paused.
- `active_position.json` parsing logic — The bot can reuse the same JSON reading logic used by the dashboard.

### Established Patterns
- Starting a runner requires spawning `python3 Neuronova/execution/bybit_paper_runner.py --symbol {SYMBOL}`.
- Stopping a runner requires sending SIGTERM to the process.

### Integration Points
- The standalone Telegram bot process will need to monitor files modified by the runner (`active_position.json`) to trigger proactive "trade executed" notifications.
- The bot needs appropriate system-level permissions to spawn the runner and monitor its state.

</code_context>

<specifics>
## Specific Ideas

- Ensure interactive inline keyboard menus are used extensively for starting/stopping the server and navigating status options.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 16-telegram-bot-for-remote-server-and-inference-control*
*Context gathered: 2026-06-01*
