import os
import yfinance as yf
import pandas as pd
from pytrends.request import TrendReq
from datetime import datetime
from sentiment_api_connector import fetch_fear_greed_index, save_sentiment_score
from fredapi import Fred
from pycoingecko import CoinGeckoAPI
import warnings

os.chdir(r"/home/prateek/Code/personal/Veryonyx/Neuronova")
# === CONFIG ===
warnings.simplefilter(action='ignore', category=FutureWarning)
FRED_API_KEY = "b5479db2f72962f2d27901f819aecf68"  # Replace with your FRED API key
fred = Fred(api_key=FRED_API_KEY)

# === Ensure Directories ===
def ensure_dirs():
    macro_dir = os.path.join("data", "macro")
    processed_dir = os.path.join( "data", "processed")
    os.makedirs(macro_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    return macro_dir

# === Yahoo Finance Series ===
def download_yfinance_series(ticker: str, interval: str = '1d', start: str = '2020-01-01') -> pd.DataFrame:
    df = yf.download(ticker, interval=interval, start=start, progress=False)
    df.reset_index(inplace=True)
    df = df.rename(columns={"Close": "value"})
    df = df[["Date", "value"]].rename(columns={"Date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp")

# === Google Trends ===
def download_google_trends(keyword: str = "crypto", geo: str = "", timeframe: str = "today 5-y") -> pd.DataFrame:
    pytrends = TrendReq()
    pytrends.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo)
    data = pytrends.interest_over_time().reset_index()
    if "isPartial" in data.columns:
        data = data.drop(columns=["isPartial"])
    data = data.rename(columns={keyword: "value"})
    data["timestamp"] = pd.to_datetime(data["date"])
    return data[["timestamp", "value"]].sort_values("timestamp")

# === FRED Fallback ===
def fetch_fred_series(series_id: str) -> pd.DataFrame:
    series = fred.get_series(series_id)
    df = pd.DataFrame({"timestamp": series.index, "value": series.values})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp")

# === CoinGecko BTC Dominance ===
def fetch_btc_dominance(days=365) -> pd.DataFrame:
    cg = CoinGeckoAPI()
    data = cg.get_coin_market_chart_by_id(id='bitcoin', vs_currency='usd', days=days)
    df = pd.DataFrame(data['market_caps'], columns=["timestamp", "value"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit='ms')
    return df.sort_values("timestamp")

# === Save Utility ===
def save_macro(df: pd.DataFrame, filename: str, macro_dir: str):
    path = os.path.join(macro_dir, filename)
    df.to_csv(path, index=False)
    print(f"[✔] Saved: {filename}")

# === Main Fetch Routine ===
def main():
    print("🚀 Starting Unified Fetch Pipeline...")
    macro_dir = ensure_dirs()

    # YFinance series
    yf_sources = {
        "^VIX": "vix.csv",
        "DX-Y.NYB": "dxy.csv"
    }

    for ticker, fname in yf_sources.items():
        try:
            print(f"Fetching {ticker}...")
            df = download_yfinance_series(ticker)
            save_macro(df, fname, macro_dir)
        except Exception as e:
            print(f"[✘] Failed to fetch {ticker}: {e}")

    # FRED fallback series
    fred_sources = {
        "FEDFUNDS": "fed_rate.csv",
        "CPIAUCSL": "inflation_cpi.csv"
    }

    for series_id, fname in fred_sources.items():
        try:
            print(f"Fetching {series_id} from FRED...")
            df = fetch_fred_series(series_id)
            save_macro(df, fname, macro_dir)
        except Exception as e:
            print(f"[✘] Failed to fetch FRED {series_id}: {e}")

    # BTC Dominance
    try:
        print("Fetching BTC Dominance from CoinGecko...")
        df = fetch_btc_dominance()
        save_macro(df, "btc_dominance.csv", macro_dir)
    except Exception as e:
        print(f"[✘] BTC Dominance fetch failed: {e}")

    # Google Trends
    try:
        print("Fetching Google Trends for 'crypto'...")
        df = download_google_trends("crypto")
        save_macro(df, "trends_crypto.csv", macro_dir)
    except Exception as e:
        print(f"[✘] Failed to fetch Google Trends: {e}")

    # Sentiment Index
    try:
        print("Fetching Fear & Greed Sentiment Index...")
        score = fetch_fear_greed_index()
        if score:
            save_sentiment_score(score)
    except Exception as e:
        print(f"[✘] Failed to fetch sentiment index: {e}")

if __name__ == "__main__":
    main()
