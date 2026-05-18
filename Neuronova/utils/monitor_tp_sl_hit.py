import os
import pandas as pd
from datetime import datetime
from update_trade_log import update_closed_trade  # utility to close trade

# === Config ===
ROOT = "Neuronova"
TRADE_LOG = os.path.join(ROOT, "logs", "trade_log.csv")
PRICE_PATH = os.path.join(ROOT, "data/processed")
INTERVAL = "15m"  # or read from config

# === Monitor TP/SL Hit ===
def monitor_tp_sl_hit():
    """
    Scan open trades in trade_log.csv. For each, check latest market data to see
    if TP or SL has been hit, and close the trade accordingly.
    """
    if not os.path.exists(TRADE_LOG):
        print("⚠️ No trade log found.")
        return

    # Load trades and filter open ones
    df = pd.read_csv(TRADE_LOG, parse_dates=["timestamp"] )
    open_trades = df[(df['status'] == 'OPEN')].copy()
    if open_trades.empty:
        print(f"{datetime.utcnow()} - No open trades to monitor.")
        return

    # Iterate and check each open trade
    for idx, trade in open_trades.iterrows():
        symbol = trade['symbol']
        tp_pct = trade['tp']
        sl_pct = trade['sl']
        entry_price = trade['entry_price']

        # Load price history for symbol
        price_file = os.path.join(PRICE_PATH, f"{symbol}_{INTERVAL}_features.csv")
        if not os.path.exists(price_file):
            print(f"⚠️ Price file not found for {symbol}")
            continue
        price_df = pd.read_csv(price_file)

        # Determine current high/low since entry timestamp
        # Find rows after entry time
        price_df['timestamp'] = pd.to_datetime(price_df['timestamp'])
        since_entry = price_df[price_df['timestamp'] >= trade['timestamp']]
        if since_entry.empty:
            continue

        # Calculate TP/SL price levels
        tp_price = entry_price * (1 + tp_pct) if trade['direction'] == 'LONG' else entry_price * (1 - tp_pct)
        sl_price = entry_price * (1 - sl_pct) if trade['direction'] == 'LONG' else entry_price * (1 + sl_pct)

        # Check for hit
        hit = None
        for _, row in since_entry.iterrows():
            high, low = row['high'], row['low']
            if trade['direction'] == 'LONG':
                if high >= tp_price:
                    hit = 'TP'
                elif low <= sl_price:
                    hit = 'SL'
            else:
                if low <= tp_price:
                    hit = 'TP'
                elif high >= sl_price:
                    hit = 'SL'
            if hit:
                break

        # If TP/SL hit, close trade
        if hit:
            print(f"{datetime.utcnow()} - {symbol} trade ID {idx} hit {hit}")
            # Call update_closed_trade with exit price based on hit level
            exit_price = tp_price if hit == 'TP' else sl_price
            # update_closed_trade expects symbol and exit_price
            update_closed_trade(symbol, exit_price)

if __name__ == '__main__':
    monitor_tp_sl_hit()