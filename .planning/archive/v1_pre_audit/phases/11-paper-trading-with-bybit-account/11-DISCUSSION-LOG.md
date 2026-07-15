# Phase 11: Paper Trading with BYBIT account - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-25
**Phase:** 11-paper-trading-with-bybit-account
**Areas discussed:** Signal Loop, Bybit Integration, Trade Log Format, Circuit Breaker, Expected PnL Lookup

---

## Signal Loop

| Option | Description | Selected |
|--------|-------------|----------|
| Polling REST | Simple, reliable, poll after candle close, 10s buffer | ✓ |
| WebSockets | Real-time stream, complex reconnections/missed messages | |

**User's choice:** Polling REST
**Notes:** 15m intervals are long enough that REST polling is extremely safe, simple, and avoids WS state bugs.

---

## Bybit Integration

| Option | Description | Selected |
|--------|-------------|----------|
| Demo Account | CCXT Bybit Demo mode, real prices/fills, virtual funds | ✓ |
| Testnet | Sandbox mode, fake prices, weird liquidity | |
| Local Simulation | Fully offline mock execution, skips API layers | |

**User's choice:** Demo Account (`demo: True` option in CCXT Bybit initialization)
**Notes:** Compares execution fidelity closest to live trading without risking capital. Asserts demo mode on start by checking balance > 1000 USDT.

---

## Trade Log Format

| Option | Description | Selected |
|--------|-------------|----------|
| CSV | Structured tabular representation, easy loading in Pandas | ✓ |
| JSONL | Streaming appends, requires extra load logic | |
| SQLite | Relational database, overengineered for 4-week scope | |

**User's choice:** CSV file
**Notes:** One CSV file per symbol per month under `logs/paper_trades/` with the designated 14-field schema.

---

## Circuit Breaker

| Option | Description | Selected |
|--------|-------------|----------|
| Active Daemon | In-process thread-safe watchdog checked before orders | ✓ |
| Passive Script | Run manually at week end | |
| Notebook Dashboard | Visual validation, manual oversight | |

**User's choice:** Active Daemon
**Notes:** Monitored continuously in-process. Pauses 48h if 7 consecutive stop-losses hit, pauses 72h if weekly drawdown exceeds 8%.

---

## Expected PnL Lookup

| Option | Description | Selected |
|--------|-------------|----------|
| Lookup Table | Stats table computed from Phase 10 backtest results | ✓ |
| Nearest Neighbor | Nearest match on raw trades database | |
| NaNs / Nulls | No backtest comparison on entry | |

**User's choice:** Lookup Table
**Notes:** Table is built once grouping trades by regime and confidence bins (`0.65-0.70`, `0.70-0.75`, `0.75-0.80`, `0.80+`).

---

## the agent's Discretion
- Code architecture and implementation details for the active daemon.
- Precise directory structures under `logs/paper_trades/`.
