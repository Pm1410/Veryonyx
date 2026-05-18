import os
import json
import time
import glob
import threading
import pandas as pd

# === Config ===
ROOT = "Neuronova"
TRADE_DIR = os.path.join(ROOT, "data", "raw", "trades")
REPLAY_SPEED = 5.0  # 1 = real-time, 5 = 5x faster

# === Global State (if needed)
current_trade_state = {}

# === Core Replay Function ===
def replay_trades(symbol: str, start_time: int = None, end_time: int = None):
    """
    Replays saved trade data for a symbol from .jsonl or .csv format.

    Args:
        symbol (str): e.g. "BTCUSDT"
        start_time (int): Optional filter (epoch ms)
        end_time (int): Optional filter (epoch ms)
    """
    trade_file = os.path.join(TRADE_DIR, f"{symbol}_trades.csv")
    if not os.path.exists(trade_file):
        print(f"[ERROR] Trade file not found: {trade_file}")
        return

    df = pd.read_csv(trade_file)
    df = df.sort_values(by='timestamp')

    if start_time:
        df = df[df['timestamp'] >= start_time]
    if end_time:
        df = df[df['timestamp'] <= end_time]

    for _, row in df.iterrows():
        trade_event = {
            "timestamp": int(row["timestamp"]),
            "price": float(row["price"]),
            "size": float(row["size"]),
            "side": row["side"]
        }

        current_trade_state[symbol] = trade_event
        print(f"[TRADE] {symbol} | {trade_event['side']} | {trade_event['size']} @ {trade_event['price']}")

        time.sleep(1.0 / REPLAY_SPEED)


# === Threaded Replay for Multi-Symbol ===
def replay_multiple_symbols(symbols: list, start_time: int = None, end_time: int = None):
    threads = []
    for sym in symbols:
        t = threading.Thread(target=replay_trades, args=(sym, start_time, end_time))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

# === Example Usage ===
if __name__ == "__main__":
    replay_multiple_symbols(["BTCUSDT", "ETHUSDT"])
