import os
import pandas as pd
from datetime import datetime
from ccxt import binance  # Or use your exchange of choice

LOG_PATH = "Neuronova/logs/trade_log.csv"

# === Setup Exchange (read-only API works)
exchange = binance({
    "enableRateLimit": True,
})

def get_latest_price(symbol: str) -> float:
    """
    Gets the current market price from exchange.
    """
    ticker = exchange.fetch_ticker(symbol)
    return float(ticker["last"])

def update_closed_trade(symbol: str, exit_price: float = None):
    """
    Updates the most recent OPEN trade for symbol and marks it CLOSED.
    Computes PnL% and logs exit price.
    """
    if not os.path.exists(LOG_PATH):
        print("⚠️ Trade log does not exist yet.")
        return

    df = pd.read_csv(LOG_PATH)
    open_trades = df[(df["symbol"] == symbol) & (df["status"] == "OPEN")]

    if open_trades.empty:
        print(f"⚠️ No OPEN trades found for {symbol}")
        return

    # Get latest trade (FIFO or LIFO depending on your strategy)
    idx = open_trades.index[-1]
    entry = df.loc[idx, "entry_price"]
    exit_price = exit_price or get_latest_price(symbol)

    pnl_pct = ((exit_price - entry) / entry) if df.loc[idx, "direction"] == "LONG" else ((entry - exit_price) / entry)

    df.loc[idx, "exit_price"] = round(exit_price, 2)
    df.loc[idx, "pnl_pct"] = round(pnl_pct, 4)
    df.loc[idx, "status"] = "CLOSED"
    df.loc[idx, "timestamp"] = datetime.utcnow()  # mark close time

    df.to_csv(LOG_PATH, index=False)
    print(f"✅ Trade for {symbol} closed at {exit_price} with PnL: {pnl_pct:.2%}")
