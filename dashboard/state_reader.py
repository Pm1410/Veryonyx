"""
state_reader.py — reads live position JSON files and monthly CSV trade logs.
No DB required. All data comes from files written by bybit_paper_runner.py.
"""

import csv
import json
import os
from datetime import datetime
from typing import Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "DOGEUSDT"]

# KPI thresholds from Phase 11 roadmap
PF_THRESHOLDS = {"green": 1.10, "amber": 0.90}   # > green = green, > amber = amber, else red
WR_THRESHOLDS = {"green": 0.51, "amber": 0.42}    # > green = green, > amber = amber, else red


def _position_path(symbol: str) -> str:
    return os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "active_position.json")


def _csv_path(symbol: str, year_month: Optional[str] = None) -> str:
    if year_month is None:
        year_month = datetime.utcnow().strftime("%Y-%m")
    return os.path.join(PROJECT_ROOT, "Neuronova", "logs", "paper_trades", f"{symbol}_{year_month}.csv")


import threading
import ccxt
import time

_price_cache = {
    "BTCUSDT": 74000.0,
    "ETHUSDT": 2000.0,
    "SOLUSDT": 80.0,
    "BNBUSDT": 600.0,
    "AVAXUSDT": 30.0,
    "DOGEUSDT": 0.15
}
_exchange = None
_thread_started = False
_lock = threading.Lock()

def _bg_price_updater():
    global _exchange, _price_cache
    while True:
        try:
            if _exchange is None:
                _exchange = ccxt.bybit({'enableRateLimit': True})
            tickers = _exchange.fetch_tickers(SYMBOLS)
            for sym in SYMBOLS:
                val = None
                for key in [sym, f"{sym[:3]}/{sym[3:]}:USDT", f"{sym[:3]}/{sym[3:]}"]:
                    if key in tickers:
                        val = float(tickers[key]['last'])
                        break
                if val is not None:
                    with _lock:
                        _price_cache[sym] = val
        except Exception as e:
            print(f"Error bulk fetching tickers in bg: {e}")
            time.sleep(5)
            continue
        time.sleep(1.5)

def start_price_updater():
    global _thread_started
    with _lock:
        if _thread_started:
            return
        _thread_started = True
    t = threading.Thread(target=_bg_price_updater, daemon=True, name="PriceUpdaterThread")
    t.start()

def update_live_prices():
    start_price_updater()

def get_live_price(symbol: str) -> Optional[float]:
    start_price_updater()
    with _lock:
        return _price_cache.get(symbol)


def get_active_position(symbol: str) -> Optional[dict]:
    """Read active_position.json for a symbol. Returns None if no position or file missing."""
    path = _position_path(symbol)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # The state file stores {"position": {...}, "trailing_exit": {...}}
        if isinstance(data, dict) and "position" in data:
            pos = data["position"]
        else:
            pos = data
        if not pos:
            return None
        
        # Enrich with live price & unrealized PnL
        live_price = get_live_price(symbol)
        if live_price is not None:
            pos["live_current_price"] = live_price
            entry_price = float(pos.get("entry_price", live_price))
            direction = int(pos.get("direction", 1))
            size = float(pos.get("size", 0.0))
            
            # Match runner's gross PnL for accurate TP/SL visual alignment
            pnl_pct = ((live_price - entry_price) / entry_price) * direction
            pnl_usd = pnl_pct * entry_price * size
            
            # Net PnL (Gross PnL - 0.04% total fees for Maker)
            net_pnl_pct = pnl_pct - 0.0004
            net_pnl_usd = net_pnl_pct * entry_price * size
            
            pos["unrealized_pnl_pct"] = pnl_pct
            pos["unrealized_pnl_usd"] = pnl_usd
            pos["unrealized_net_pnl_pct"] = net_pnl_pct
            pos["unrealized_net_pnl_usd"] = net_pnl_usd
        else:
            pos["live_current_price"] = pos.get("current_price") or pos.get("entry_price")
            pos["unrealized_pnl_pct"] = pos.get("pnl_pct", 0.0)
            pos["unrealized_pnl_usd"] = 0.0
            
        return pos
    except Exception:
        return None


def get_monthly_trades(symbol: str, months_back: int = 2) -> list:
    """
    Read closed trades from the monthly CSV files.
    Returns list of dicts for current month and previous months_back months.
    """
    trades = []
    now = datetime.utcnow()
    for delta in range(months_back):
        if delta == 0:
            ym = now.strftime("%Y-%m")
        else:
            month = now.month - delta
            year = now.year
            while month <= 0:
                month += 12
                year -= 1
            ym = f"{year}-{month:02d}"
        path = _csv_path(symbol, ym)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["symbol"] = symbol
                    # Convert numeric fields
                    for field in ["direction", "entry_price", "exit_price", "pnl_pct",
                                  "confidence", "regime", "atr_at_entry", "tp_set",
                                  "sl_set", "hours_held", "backtest_expected_pnl",
                                  "cumulative_pnl", "winrate"]:
                        if field in row and row[field] not in ("", None):
                            try:
                                row[field] = float(row[field])
                            except ValueError:
                                pass
                    for field in ["wins", "losses"]:
                        if field in row and row[field] not in ("", None):
                            try:
                                row[field] = int(row[field])
                            except ValueError:
                                pass
                    trades.append(row)
        except Exception:
            continue
    return trades


def _kpi_color(value: float, thresholds: dict) -> str:
    if value >= thresholds["green"]:
        return "green"
    elif value >= thresholds["amber"]:
        return "amber"
    return "red"


def get_kpis(symbol: str) -> dict:
    """Compute KPIs from monthly trade history."""
    trades = get_monthly_trades(symbol, months_back=2)
    if not trades:
        return {
            "symbol": symbol,
            "total_trades": 0,
            "win_rate": 0.0,
            "win_rate_color": "amber",
            "profit_factor": 0.0,
            "profit_factor_color": "amber",
            "avg_rr": 0.0,
            "cumulative_pnl": 0.0,
            "weekly_pnl": 0.0,
        }

    wins = sum(1 for t in trades if float(t.get("pnl_pct", 0) or 0) > 0)
    losses = sum(1 for t in trades if float(t.get("pnl_pct", 0) or 0) <= 0)
    total = len(trades)
    win_rate = wins / total if total > 0 else 0.0

    gross_profit = sum(float(t.get("pnl_pct", 0) or 0) for t in trades if float(t.get("pnl_pct", 0) or 0) > 0)
    gross_loss = abs(sum(float(t.get("pnl_pct", 0) or 0) for t in trades if float(t.get("pnl_pct", 0) or 0) <= 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    # Average R:R from tp_set/sl_set
    rr_values = []
    for t in trades:
        tp = float(t.get("tp_set", 0) or 0)
        sl = float(t.get("sl_set", 0) or 0)
        if sl > 0:
            rr_values.append(tp / sl)
    avg_rr = sum(rr_values) / len(rr_values) if rr_values else 0.0

    cum_pnl = sum(float(t.get("pnl_pct", 0) or 0) for t in trades)

    # Weekly PnL: trades in last 7 days
    cutoff = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    weekly_pnl = 0.0
    for t in trades:
        ts_str = t.get("timestamp", "")
        if ts_str:
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", ""))
                days_ago = (datetime.utcnow() - ts).days
                if days_ago <= 7:
                    weekly_pnl += float(t.get("pnl_pct", 0) or 0)
            except Exception:
                pass

    return {
        "symbol": symbol,
        "total_trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 4),
        "win_rate_color": _kpi_color(win_rate, WR_THRESHOLDS),
        "profit_factor": round(profit_factor, 3),
        "profit_factor_color": _kpi_color(profit_factor, PF_THRESHOLDS),
        "avg_rr": round(avg_rr, 3),
        "cumulative_pnl": round(cum_pnl, 6),
        "weekly_pnl": round(weekly_pnl, 6),
    }


def get_equity_curve(symbol: str) -> list:
    """Return list of {timestamp, cumulative_pnl} for the equity chart."""
    trades = get_monthly_trades(symbol, months_back=3)
    curve = []
    running = 0.0
    for t in sorted(trades, key=lambda x: x.get("timestamp", "")):
        pnl = float(t.get("pnl_pct", 0) or 0)
        running += pnl
        curve.append({
            "timestamp": t.get("timestamp", ""),
            "cumulative_pnl": round(running * 100, 4),  # as percentage
            "pnl_pct": round(pnl * 100, 4),
            "exit_reason": t.get("exit_reason", ""),
            "direction": t.get("direction", 0),
        })
    return curve


def get_runner_telemetry(symbol: str) -> Optional[dict]:
    """Read runner_telemetry.json for a symbol. Returns None if missing or invalid.
    Auto-normalises timestamp fields to end with 'Z' for correct browser UTC parsing."""
    path = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "runner_telemetry.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
        # Ensure ISO timestamps carry the Z suffix so JS Date() parses them as UTC
        for ts_key in ("next_candle_close_utc", "last_update_utc"):
            v = data.get(ts_key)
            if v and isinstance(v, str) and not v.endswith("Z"):
                data[ts_key] = v + "Z"
        return data
    except Exception:
        return None


def get_all_state() -> dict:
    """Aggregate full state for all symbols — used for initial page load and WS push."""
    positions = {}
    kpis = {}
    telemetry = {}
    for symbol in SYMBOLS:
        positions[symbol] = get_active_position(symbol)
        kpis[symbol] = get_kpis(symbol)
        telemetry[symbol] = get_runner_telemetry(symbol)
    return {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "positions": positions,
        "kpis": kpis,
        "telemetry": telemetry,
    }
