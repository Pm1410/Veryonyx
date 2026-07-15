import os, sys
from fetch_ohlcv import fetch_binance_ohlcv, save_data
from fetch_metrics import main as fetch_metrics

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

def fetch_veil_r_data():
    symbols_ohlcv = ["BNBUSDT", "DOGEUSDT"]
    symbols_metrics = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "DOGEUSDT"]
    
    # 1. Fetch OHLCV for BNB and DOGE (15m only, ~200,000 candles)
    for sym in symbols_ohlcv:
        print(f"Fetching OHLCV for {sym} (15m)...")
        try:
            df = fetch_binance_ohlcv(sym, "15m", 200_000)
            if not df.empty:
                save_data(df, sym, "15m", mode="raw")
        except Exception as e:
            print(f"Failed OHLCV fetch for {sym}: {e}")

    # 2. Fetch metrics for BTC, ETH, BNB, DOGE
    for sym in symbols_metrics:
        print(f"Fetching metrics for {sym}...")
        try:
            fetch_metrics(sym)
        except Exception as e:
            print(f"Failed metrics fetch for {sym}: {e}")

if __name__ == "__main__":
    fetch_veil_r_data()
