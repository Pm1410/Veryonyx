import os
import pandas as pd
from datetime import datetime, timedelta
from update_trade_log import update_closed_trade

# === Config ===
ROOT = "Neuronova"
TRADE_LOG = os.path.join(ROOT, "logs", "trade_log.csv")
INTERVAL_CHECK = 5  # minutes between checks
CANDLE_LOOKBACK = 10
DATA_PATH = os.path.join(ROOT, "data/processed")  # {symbol}_{interval}_features.csv

# === Exit Monitor ===

def load_open_trades():
    if not os.path.exists(TRADE_LOG):
        return pd.DataFrame()
    df = pd.read_csv(TRADE_LOG, parse_dates=["timestamp"] )
    return df[df['status'] == 'OPEN'].copy()


def check_and_exit_trades():
    open_trades = load_open_trades()
    if open_trades.empty:
        print(f"{datetime.utcnow()} - No open trades to monitor.")
        return

    for idx, trade in open_trades.iterrows():
        symbol = trade['symbol']
        entry_time = trade['timestamp']

        # Load recent price data
        file_path = os.path.join(DATA_PATH, f"{symbol}_{trade.get('interval','15m')}_features.csv")
        if not os.path.exists(file_path):
            print(f"Price data not found for {symbol}")
            continue
        prices = pd.read_csv(file_path, parse_dates=['timestamp'])

        # Only consider candles after entry
        recent = prices[prices['timestamp'] >= entry_time].tail(CANDLE_LOOKBACK)
        if recent.empty:
            continue

        # Custom exit logic: time-based or reverse signal
        # Example: exit after N minutes or if model now suggests opposite direction
        # For simplicity, exit if open > INTERVAL_CHECK * CANDLE_LOOKBACK minutes
        elapsed = datetime.utcnow() - datetime.fromtimestamp(entry_time.timestamp())
        max_duration = timedelta(minutes=INTERVAL_CHECK * CANDLE_LOOKBACK)
        if elapsed >= max_duration:
            print(f"{datetime.utcnow()} - Exiting {symbol} trade due to timeout.")
            # Use last close as exit price
            exit_price = recent['close'].iloc[-1]
            update_closed_trade(symbol, exit_price)

if __name__ == '__main__':
    check_and_exit_trades()
