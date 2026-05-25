"""
Paper Trade Logger — 14-field CSV writer for paper trading records.
Writes one monthly CSV file per symbol under Neuronova/logs/paper_trades/.

File format: {symbol}_{YYYY-MM}.csv
Example:     Neuronova/logs/paper_trades/BTCUSDT_2026-05.csv

Usage:
    from Neuronova.utils.paper_trade_logger import log_trade

    log_trade({
        "timestamp": "2026-05-25T09:00:00",
        "symbol": "BTCUSDT",
        "direction": 1,
        "entry_price": 67800.0,
        "exit_price": 68500.0,
        "pnl_pct": 0.0098,
        "exit_reason": "take_profit",
        "confidence": 0.73,
        "regime": 1,
        "atr_at_entry": 450.0,
        "tp_set": 0.012,
        "sl_set": 0.007,
        "hours_held": 4.5,
        "backtest_expected_pnl": 0.008,
    }, symbol="BTCUSDT")
"""

import csv
import os
from datetime import datetime
from typing import Dict, Any

# Exact 14-field schema — order is canonical, do not change
TRADE_LOG_FIELDS = [
    "timestamp",
    "symbol",
    "direction",
    "entry_price",
    "exit_price",
    "pnl_pct",
    "exit_reason",
    "confidence",
    "regime",
    "atr_at_entry",
    "tp_set",
    "sl_set",
    "hours_held",
    "backtest_expected_pnl",
]

LOG_DIR = os.path.join("Neuronova", "logs", "paper_trades")


def log_trade(trade: Dict[str, Any], symbol: str) -> str:
    """
    Append a closed trade record to the monthly CSV file for the given symbol.

    Args:
        trade: Dict with keys from TRADE_LOG_FIELDS. Missing keys become empty string.
        symbol: Trading pair symbol, e.g. "BTCUSDT". Used for file naming.

    Returns:
        Path to the CSV file that was written.
    """
    month = datetime.utcnow().strftime("%Y-%m")
    path = os.path.join(LOG_DIR, f"{symbol}_{month}.csv")
    os.makedirs(LOG_DIR, exist_ok=True)

    file_exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: trade.get(k, "") for k in TRADE_LOG_FIELDS})

    direction_str = "LONG" if trade.get("direction", 1) == 1 else "SHORT"
    pnl = trade.get("pnl_pct", 0)
    pnl_emoji = "✅" if float(pnl) > 0 else "❌"
    print(
        f"📝 Trade logged: {trade.get('symbol', symbol)} {direction_str} "
        f"@ {trade.get('entry_price', '?')} → {trade.get('exit_reason', '?')} "
        f"| PnL: {pnl_emoji} {float(pnl):.3%} | file: {path}"
    )

    return path
