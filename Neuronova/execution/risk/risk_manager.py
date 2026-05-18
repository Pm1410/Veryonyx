import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# === CONFIG ===
MAX_CAPITAL_PER_TRADE = 0.1       # Max 10% per trade
DAILY_LOSS_LIMIT_PCT = -0.05      # Stop if losses exceed -5% in 24h
MAX_OPEN_TRADES = 3
TRADING_LOG_PATH = "Neuronova/logs/trade_log.csv"
BANNED_HOURS = [(0, 3)]  # UTC hours to avoid trading (e.g., 00:00–03:59 UTC)
COIN_EXPOSURE_LIMIT = 0.3         # Max 30% capital in a single coin
TRAILING_LOSS_THRESHOLD = -0.10   # -10% capital drawdown triggers trading halt
PNL_VOLATILITY_WINDOW = 10        # Window to measure volatility
PNL_VOLATILITY_THRESHOLD = 0.07   # Stddev above this halts trading


# === RISK CHECK ENGINE ===
def is_trade_allowed(symbol: str, position_size: float, current_pnl_pct: float, 
                     timestamp: datetime = None) -> bool:
    """
    Main risk gate. Returns True if all checks pass.
    """
    now = timestamp or datetime.utcnow()
    hour = now.hour

    # === Time-of-day block ===
    for start, end in BANNED_HOURS:
        if start <= hour <= end:
            print("❌ Risk block: time-of-day restriction")
            return False

    # === Size Cap Check ===
    if position_size > MAX_CAPITAL_PER_TRADE:
        print("❌ Risk block: position size too large")
        return False

    # === Open Trade Count ===
    if os.path.exists(TRADING_LOG_PATH):
        df = pd.read_csv(TRADING_LOG_PATH)
        df_open = df[df["status"] == "OPEN"]
        if len(df_open) >= MAX_OPEN_TRADES:
            print("❌ Risk block: max open trades reached")
            return False

        # === Coin Exposure Limit ===
        capital_in_coin = df_open[df_open["symbol"] == symbol]["position_size"].sum()
        if capital_in_coin > COIN_EXPOSURE_LIMIT:
            print(f"❌ Risk block: overexposure to {symbol} ({capital_in_coin:.2f})")
            return False

        # === 24h PnL Check ===
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        last_24h = df[df["timestamp"] > now - timedelta(hours=24)]
        daily_pnl = last_24h["pnl_pct"].sum()
        if daily_pnl < DAILY_LOSS_LIMIT_PCT:
            print(f"❌ Risk block: 24h loss cap triggered ({daily_pnl:.2%})")
            return False

        # === PnL Volatility Filter ===
        if len(last_24h) >= PNL_VOLATILITY_WINDOW:
            pnl_volatility = last_24h["pnl_pct"].tail(PNL_VOLATILITY_WINDOW).std()
            if pnl_volatility > PNL_VOLATILITY_THRESHOLD:
                print(f"❌ Risk block: high PnL volatility ({pnl_volatility:.2%})")
                return False

        # === Trailing Capital Loss (Drawdown) ===
        capital_history = df["capital"] if "capital" in df.columns else None
        if capital_history is not None and len(capital_history) >= 2:
            max_capital = capital_history.max()
            current_capital = capital_history.iloc[-1]
            trailing_loss = (current_capital - max_capital) / max_capital
            if trailing_loss < TRAILING_LOSS_THRESHOLD:
                print(f"❌ Risk block: trailing capital loss ({trailing_loss:.2%})")
                return False

    # === Drawdown Filter ===
    if current_pnl_pct < -0.03:
        print("❌ Risk block: drawdown on last trade exceeds threshold")
        return False

    return True
