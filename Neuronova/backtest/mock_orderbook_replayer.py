import os
import json
import time
import glob
import threading
from datetime import datetime

# === Config ===
ROOT = "Neuronova"
ORDERBOOK_DIR = os.path.join(ROOT, "data", "raw", "orderbook")
REPLAY_SPEED = 5.0  # 1 = real-time, 5 = 5x faster

# === Global State (Shared between scripts if needed) ===
current_orderbook_state = {}

# === Core Replay Logic ===
def replay_orderbook(symbol: str, start_time: int = None, end_time: int = None):
    """
    Replays saved order book snapshots for a symbol.

    Args:
        symbol (str): Symbol like 'BTCUSDT'
        start_time (int): Start timestamp in ms (optional)
        end_time (int): End timestamp in ms (optional)
    """
    file_pattern = os.path.join(ORDERBOOK_DIR, f"{symbol}_*.json")
    files = sorted(glob.glob(file_pattern))

    if not files:
        print(f"[ERROR] No orderbook files found for symbol {symbol}")
        return

    for file in files:
        # Extract timestamp
        ts = int(file.split("_")[-1].replace(".json", ""))
        if start_time and ts < start_time:
            continue
        if end_time and ts > end_time:
            break

        # Load snapshot
        with open(file, "r") as f:
            snapshot = json.load(f)

        # Simulate delay based on timestamp difference
        current_orderbook_state[symbol] = snapshot
        print(f"[REPLAY] {symbol} @ {ts}: bids/asks={len(snapshot['bids'])}/{len(snapshot['asks'])}")

        # Replay speed logic (acceleration)
        if REPLAY_SPEED > 0:
            time.sleep(1.0 / REPLAY_SPEED)

# === Threaded Replay for Multi-Symbol Support ===
def replay_multiple_symbols(symbols: list, start_time: int = None, end_time: int = None):
    threads = []
    for sym in symbols:
        t = threading.Thread(target=replay_orderbook, args=(sym, start_time, end_time))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

# === Example Use Case ===
if __name__ == "__main__":
    # Replay BTC and ETH orderbooks from start
    replay_multiple_symbols(["BTCUSDT", "ETHUSDT"])
