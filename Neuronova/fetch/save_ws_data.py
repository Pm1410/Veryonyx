import asyncio
import websockets
import json
import pandas as pd
import os
import sys
from datetime import datetime, timezone, timedelta

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.realtime_features import RealTimeFeatureExtractor

# === CONFIG ===
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVALS = ["15m"]
WS_URL = "wss://stream.bybit.com/v5/public/linear"
SAVE_BASE_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "data"))


# === State ===
extractors = {symbol: RealTimeFeatureExtractor(maxlen=1500) for symbol in SYMBOLS}
features_buffer = {symbol: [] for symbol in SYMBOLS}
LAST_SAVE_TIME = {symbol: datetime.now(timezone.utc) for symbol in SYMBOLS}

# === Save periodically ===
def should_flush(symbol, interval_sec=10):
    now = datetime.now(timezone.utc)
    if (now - LAST_SAVE_TIME[symbol]).total_seconds() >= interval_sec:
        LAST_SAVE_TIME[symbol] = now
        return True
    return False

async def flush_to_disk(symbol):
    for interval in INTERVALS:
        dir_path = os.path.join(SAVE_BASE_DIR, symbol, interval)
        os.makedirs(dir_path, exist_ok=True)
        file_path = os.path.join(dir_path, "live_rl_input.parquet")

        try:
            # ✅ Always trim to last 1500 rows
            valid_entries = [f for f in features_buffer[symbol] if isinstance(f, dict)]
            trimmed_entries = valid_entries[-1500:]  # even if fewer than 1500

            # ✅ Reset the in-memory buffer to only trimmed entries
            features_buffer[symbol] = trimmed_entries

            if not trimmed_entries:
                print(f"[⚠] No valid features to save for {symbol}")
                return

            df = pd.DataFrame(trimmed_entries)
            # ✅ Async thread wrapper to prevent blocking the websocket loop
            await asyncio.to_thread(df.to_parquet, file_path, index=False)

            clean_path = file_path.replace(os.sep, "/")
            print(f"[💾] Saved {len(trimmed_entries)} rows to {clean_path}")
        except Exception as e:
            print(f"❌ Parquet Save Error ({symbol}): {e}")


# === Parse Orderbook ===
def parse_orderbook(msg, symbol):
    data = msg.get("data", {})
    bids_raw = data.get("b", [])
    asks_raw = data.get("a", [])

    bids = [(float(price), float(size)) for price, size, *_ in bids_raw if price and size]
    asks = [(float(price), float(size)) for price, size, *_ in asks_raw if price and size]

    min_len = min(len(bids), len(asks))
    bids, asks = bids[:min_len], asks[:min_len]

    if bids and asks:
        extractors[symbol].update_orderbook(bids, asks)

# === Parse Trades ===
def parse_trades(msg, symbol):
    data = msg.get("data", [])
    if isinstance(data, list):
        for trade in data:
            try:
                price = float(trade["p"])
                size = float(trade["v"])
                side = trade["S"]
                extractors[symbol].update_trade(price, size, side)
            except Exception as e:
                print(f"⚠️ Trade parse error for {symbol}: {e}")

# === Per-symbol WebSocket Handler ===
async def run_symbol_ws(symbol):
    while True:
        try:
            async with websockets.connect(WS_URL, ping_interval=15, ping_timeout=30) as ws:
                sub_msg = {
                    "op": "subscribe",
                    "args": [f"orderbook.1.{symbol}", f"publicTrade.{symbol}"]
                }
                await ws.send(json.dumps(sub_msg))
                print(f"📡 Subscribed to {sub_msg['args']} for {symbol}")

                while True:
                    raw_msg = await ws.recv()
                    msg = json.loads(raw_msg)
                    topic = msg.get("topic", "")

                    if topic.endswith(symbol):
                        if topic.startswith("orderbook"):
                            parse_orderbook(msg, symbol)
                        elif topic.startswith("publicTrade"):
                            parse_trades(msg, symbol)

                        try:
                            features = extractors[symbol].extract_features()
                            if isinstance(features, dict):
                                features["timestamp"] = datetime.now(timezone.utc).isoformat()
                                features_buffer[symbol].append(features)

                                # Cap buffer size
                                if len(features_buffer[symbol]) > 1500:
                                    features_buffer[symbol].pop(0)

                                if should_flush(symbol):
                                    await flush_to_disk(symbol)

                                print(f"✅ [{symbol}] {features['timestamp']} | Spread: {features.get('spread', 0):.4f} | Buffer: {len(features_buffer[symbol])}")

                        except Exception as e:
                            print(f"❌ Feature Extraction Error ({symbol}): {e}")

                    await asyncio.sleep(0.3)

        except Exception as e:
            print(f"❌ WebSocket Error ({symbol}): {e}")
            await asyncio.sleep(5)

# === Launch All Streams with Stagger ===
async def staggered_start():
    tasks = []
    for i, symbol in enumerate(SYMBOLS):
        await asyncio.sleep(0.25 * i)
        tasks.append(asyncio.create_task(run_symbol_ws(symbol)))
    await asyncio.gather(*tasks)

# === Entry ===
if __name__ == "__main__":
    print("🚀 Starting Neuronova Real-Time Orderbook + Trades Stream...")
    asyncio.run(staggered_start())
