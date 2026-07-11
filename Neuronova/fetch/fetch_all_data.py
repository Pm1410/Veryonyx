# fetch_all_data.py
import os
import pandas as pd
from datetime import datetime
import sys

from fetch_macro_data import main as fetch_macro
from fetch_ohlcv import fetch_binance_ohlcv, save_data
from sentiment_api_connector import fetch_fear_greed_index, save_sentiment_score
from fetch_funding_rates import fetch_funding_history
from fetch_metrics import main as fetch_metrics
from fetch_liquidations import main as fetch_liquidations

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CANDLE_COUNTS = {
    "1m": 300_000,
    "5m": 250_000,
    "15m": 200_000,
    "30m": 100_000,
    "1h": 80_000,
    "4h": 40_000,
    "1d": 20_000,
}


os.chdir(PROJECT_ROOT)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"]
TIMEFRAMES = ["15m", "1h", "4h", "1d"]
DATA_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "data"))

def fetch_and_save_ohlcv():
    for symbol in SYMBOLS:
        for tf in TIMEFRAMES:
            print(f"\n[🔁] Fetching OHLCV: {symbol}-{tf}")
            try:
                total = CANDLE_COUNTS.get(tf, 200_000)  # Default fallback
                df = fetch_binance_ohlcv(symbol=symbol, interval=tf, total_candles=total)
                save_data(df, symbol, tf, mode="raw")
            except Exception as e:
                print(f"[⚠️] OHLCV fetch failed for {symbol}-{tf}: {e}")

def fetch_and_save_sentiment():
    print(f"\n🧠 Fetching Sentiment...")
    score = fetch_fear_greed_index()
    if score:
        score["timestamp"] = datetime.utcnow()
        save_sentiment_score(score)

def fetch_and_save_funding():
    for symbol in SYMBOLS:
        print(f"\n💸 Fetching Funding Rates: {symbol}")
        try:
            fetch_funding_history(symbol)
        except Exception as e:
            print(f"[⚠️] Funding fetch failed for {symbol}: {e}")

def fetch_and_save_metrics():
    for symbol in SYMBOLS:
        print(f"\n📊 Fetching Metrics (Open Interest, L/S): {symbol}")
        try:
            fetch_metrics(symbol)
        except Exception as e:
            print(f"[⚠️] Metrics fetch failed for {symbol}: {e}")

def main():
    print("🚀 Starting Unified Fetch Pipeline...")


    # 1. Macro data + Google Trends
    fetch_macro()

    # 2. OHLCV (multi-symbol, multi-timeframe)
    fetch_and_save_ohlcv()

    # 3. Sentiment Score
    fetch_and_save_sentiment()
    
    # 4. Funding Rates
    fetch_and_save_funding()
    
    # 5. Metrics (Open Interest, L/S)
    fetch_and_save_metrics()

    print("\n✅ All data fetched successfully!")

if __name__ == "__main__":
    main()
