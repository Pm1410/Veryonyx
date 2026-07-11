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

# Exact 14-field schema + analytics — order is canonical, do not change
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
    "cumulative_pnl",
    "wins",
    "losses",
    "winrate"
]

# Use an absolute path anchored to this file's location so the log directory
# resolves correctly regardless of CWD or how the runner process is launched.
# This file lives at: <project_root>/Neuronova/utils/paper_trade_logger.py
# So PROJECT_ROOT = two levels up, and LOG_DIR = PROJECT_ROOT/Neuronova/logs/paper_trades
_HERE = os.path.dirname(os.path.abspath(__file__))          # …/Neuronova/utils
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))     # …/Veryonyx
LOG_DIR = os.path.join(_PROJECT_ROOT, "Neuronova", "logs", "paper_trades")


def log_trade(trade: Dict[str, Any], symbol: str) -> str:
    """
    Append a closed trade record to the monthly CSV file for the given symbol.
    Calculates cumulative analytics by reading the previous row if it exists.

    Args:
        trade: Dict with keys from TRADE_LOG_FIELDS.
        symbol: Trading pair symbol, e.g. "BTCUSDT". Used for file naming.

    Returns:
        Path to the CSV file that was written.
    """
    month = datetime.utcnow().strftime("%Y-%m")
    path = os.path.join(LOG_DIR, f"{symbol}_{month}.csv")
    os.makedirs(LOG_DIR, exist_ok=True)

    file_exists = os.path.exists(path)
    
    # Initialize analytics
    cum_pnl = 0.0
    wins = 0
    losses = 0
    
    # Read previous analytics from the last row if file exists
    if file_exists:
        try:
            with open(path, "r", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if rows:
                    last_row = rows[-1]
                    cum_pnl = float(last_row.get("cumulative_pnl", 0.0) or 0.0)
                    wins = int(last_row.get("wins", 0) or 0)
                    losses = int(last_row.get("losses", 0) or 0)
        except Exception as e:
            print(f"⚠️ Could not read previous analytics from log: {e}")
            
    # Update analytics with current trade
    current_pnl = float(trade.get("pnl_pct", 0.0))
    cum_pnl += current_pnl
    if current_pnl > 0:
        wins += 1
    elif current_pnl <= 0:
        # Note: exactly 0 is typically counted as a loss in RR metrics since fees eat it,
        # or we just count it as loss for conservatism.
        losses += 1
        
    total_trades = wins + losses
    winrate = (wins / total_trades) if total_trades > 0 else 0.0
    
    trade["cumulative_pnl"] = cum_pnl
    trade["wins"] = wins
    trade["losses"] = losses
    trade["winrate"] = winrate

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
        f"| PnL: {pnl_emoji} {float(pnl):.3%} | Cum PnL: {cum_pnl:.3%} | WR: {winrate:.1%} ({wins}W/{losses}L) | file: {path}"
    )

    return path
