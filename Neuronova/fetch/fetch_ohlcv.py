import ccxt
import pandas as pd
import os
import time
import sys
from datetime import datetime

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SAVE_BASE_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "data"))

# === CONFIG ===
EXCHANGE = ccxt.binance({'enableRateLimit': True})
MAX_PER_CALL = 1000
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]

CANDLE_COUNTS = {
    "1m": 300_000,
    "5m": 250_000,
    "15m": 200_000,
    "30m": 100_000,
    "1h": 80_000,
    "4h": 40_000,
    "1d": 20_000,
}

# === UTILS ===
def interval_to_milliseconds(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    return value * {
        'm': 60_000,
        'h': 3_600_000,
        'd': 86_400_000
    }[unit]

def ensure_path(symbol, interval):
    path = os.path.join(SAVE_BASE_DIR, symbol, interval)
    os.makedirs(path, exist_ok=True)
    return path

def save_data(df, symbol, interval, mode="raw"):
    if df.empty:
        print(f"⚠️ Skipping save: Empty DataFrame for {symbol}-{interval}")
        return
    path = ensure_path(symbol, interval)
    file_path = os.path.join(path, f"{mode}.parquet")
    df.to_parquet(file_path, index=False)
    print(f"💾 Saved {mode} data: {symbol}-{interval} → {file_path}")

# === HISTORICAL FETCH ===
def fetch_binance_ohlcv(symbol, interval, total_candles):
    print(f"\n📦 Auditing {symbol} | {interval} for gaps...")
    ms_per_candle = interval_to_milliseconds(interval)
    
    # Check for existing data
    path = ensure_path(symbol, interval)
    file_path = os.path.join(path, "raw.parquet")
    
    existing_df = pd.DataFrame()
    last_timestamp = None
    
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_parquet(file_path)
            if not existing_df.empty:
                existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"])
                last_timestamp = existing_df["timestamp"].max()
                print(f"📊 Found existing data up to {last_timestamp}")
        except Exception as e:
            print(f"⚠️ Could not read existing data: {e}")

    # Determine fetch range
    now_ms = EXCHANGE.milliseconds()
    if last_timestamp:
        # Incremental fetch from last_timestamp to now
        since = int(last_timestamp.timestamp() * 1000) + ms_per_candle
        print(f"🔄 Fetching incrementally since {last_timestamp}...")
    else:
        # Full fetch
        since = now_ms - total_candles * ms_per_candle
        print(f"📥 Fetching full range: {total_candles} candles...")

    all_candles = []
    current_since = since
    
    while current_since < now_ms:
        try:
            limit = min(MAX_PER_CALL, (now_ms - current_since) // ms_per_candle)
            if limit <= 0:
                break
                
            candles = EXCHANGE.fetch_ohlcv(symbol, timeframe=interval, since=current_since, limit=limit)
            if not candles:
                break
            
            all_candles += candles
            current_since = candles[-1][0] + ms_per_candle
            print(f"⏳ Progress: {len(all_candles)} new candles | Next since: {pd.to_datetime(current_since, unit='ms')}")
            time.sleep(EXCHANGE.rateLimit / 1000)
            
            if len(all_candles) >= total_candles and not last_timestamp:
                break
                
        except Exception as e:
            print(f"❌ Error during fetch: {e}")
            time.sleep(5)

    if not all_candles:
        print("✅ Data is already up to date.")
        return existing_df

    new_df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
    
    if not existing_df.empty:
        combined_df = pd.concat([existing_df, new_df]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        return combined_df
    else:
        return new_df.sort_values("timestamp")

# === LIVE FETCH ===
def fetch_binance_live(symbol, interval, lookback=1000):
    print(f"\n📡 Fetching live data: {symbol}-{interval} | Lookback={lookback}")
    try:
        # Use futures for live data if preferred, but keeping spot for now as per current config
        candles = EXCHANGE.fetch_ohlcv(symbol, timeframe=interval, limit=lookback)
        if not candles:
            print("⚠️ No live candles returned.")
            return pd.DataFrame()

        df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.sort_values("timestamp")
    except Exception as e:
        print(f"❌ Live fetch error: {e}")
        return pd.DataFrame()

# === MAIN ===
def main():
    print("🚀 Starting OHLCV fetch pipeline...")
    for symbol in SYMBOLS:
        for interval in TIMEFRAMES:
            try:
                total = CANDLE_COUNTS.get(interval, 1000)
                df = fetch_binance_ohlcv(symbol, interval, total_candles=total)
                if not df.empty:
                    save_data(df, symbol, interval, mode="raw")

                # Live data is just a snapshot, raw is the main historical record
                live_df = fetch_binance_live(symbol, interval, lookback=1000)
                if not live_df.empty:
                    save_data(live_df, symbol, interval, mode="live")
            except Exception as e:
                print(f"❌ Failed: {symbol}-{interval} | {e}")

    print("\n✅ OHLCV fetch complete.")

if __name__ == "__main__":
    main()
