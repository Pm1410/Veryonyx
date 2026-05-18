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
EXCHANGE = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

def ensure_path(symbol):
    path = os.path.join(SAVE_BASE_DIR, symbol, "funding")
    os.makedirs(path, exist_ok=True)
    return path

def fetch_funding_history(symbol):
    print(f"\n📡 Fetching Funding Rate history for {symbol}...")
    path = ensure_path(symbol)
    file_path = os.path.join(path, "funding_history.parquet")
    
    existing_df = pd.DataFrame()
    since = None
    
    if os.path.exists(file_path):
        try:
            existing_df = pd.read_parquet(file_path)
            if not existing_df.empty:
                existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"])
                since = int(existing_df["timestamp"].max().timestamp() * 1000) + 1
                print(f"📊 Found existing funding data up to {existing_df['timestamp'].max()}")
        except Exception as e:
            print(f"⚠️ Could not read existing funding data: {e}")

    all_funding = []
    
    try:
        # Binance fetchFundingRateHistory
        history = EXCHANGE.fetch_funding_rate_history(symbol, since=since)
        if history:
            for item in history:
                all_funding.append({
                    "timestamp": item["timestamp"],
                    "funding_rate": item["fundingRate"],
                    "datetime": item["datetime"]
                })
            print(f"✅ Fetched {len(all_funding)} new funding records.")
    except Exception as e:
        print(f"❌ Error fetching funding history: {e}")

    if not all_funding:
        print("✅ Funding data is already up to date.")
        return existing_df

    new_df = pd.DataFrame(all_funding)
    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
    
    if not existing_df.empty:
        combined_df = pd.concat([existing_df, new_df]).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        combined_df.to_parquet(file_path, index=False)
        return combined_df
    else:
        new_df.to_parquet(file_path, index=False)
        return new_df

def main():
    print("🚀 Starting Funding Rate fetch pipeline...")
    for symbol in SYMBOLS:
        try:
            fetch_funding_history(symbol)
        except Exception as e:
            print(f"❌ Failed to fetch funding for {symbol}: {e}")
    print("\n✅ Funding Rate fetch complete.")

if __name__ == "__main__":
    main()
