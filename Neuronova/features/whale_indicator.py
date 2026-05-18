# Neuronova/features/whale/whale_indicator.py

import os
import sys
import pandas as pd
import numpy as np
from scipy.stats import zscore


# === Set Project Root ===
PROJECT_ROOT = r"/home/prateek/Code/personal/Veryonyx/Neuronova"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SAVE_BASE_DIR = os.path.abspath(os.path.join(PROJECT_ROOT, "data"))

def compute_whale_signals(df, window=30, ema_alpha=0.2, event_quantile=0.95):
    df = df.copy()
    signals = pd.DataFrame()
    signals["timestamp"] = df["timestamp"]

    has_volume = "volume" in df.columns
    has_buy_volume = "buy_volume" in df.columns

    if not has_volume and not has_buy_volume:
        raise ValueError("❌ Missing required columns: at least 'volume' or 'buy_volume' is required in raw.csv")

    whale_score = 0

    if has_volume:
        # Smooth volume first using EMA
        df["volume_ema"] = df["volume"].ewm(alpha=ema_alpha, min_periods=1).mean()
        df["volume_z"] = zscore(df["volume_ema"].rolling(window=window, min_periods=1).mean().fillna(0))
        signals["volume_z"] = df["volume_z"]
        whale_score += df["volume_z"].abs()
    else:
        df["volume_z"] = 0

    if has_buy_volume:
        df["buy_volume_ema"] = df["buy_volume"].ewm(alpha=ema_alpha, min_periods=1).mean()
        df["buy_vol_z"] = zscore(df["buy_volume_ema"].rolling(window=window, min_periods=1).mean().fillna(0))
        signals["buy_vol_z"] = df["buy_vol_z"]
        whale_score += df["buy_vol_z"].abs()
    else:
        df["buy_vol_z"] = 0

    # Whale score is combined z-scores
    signals["whale_score"] = whale_score

    # Dynamically choose the whale event threshold
    dynamic_thresh = whale_score.quantile(event_quantile)
    signals["whale_event"] = (whale_score > dynamic_thresh).astype(int)

    print(f"📊 Whale score threshold (quantile {event_quantile*100:.0f}%): {dynamic_thresh:.4f}")
    print(signals["whale_event"].value_counts())

    return signals[["timestamp", "whale_score", "whale_event"]]

def generate_whale_signal(symbol="BTCUSDT", interval="15m"):
    input_path = os.path.join(SAVE_BASE_DIR, symbol, interval, "raw.csv")
    output_dir = os.path.join(SAVE_BASE_DIR, "signals", "whale", symbol, interval)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"❌ Missing raw price file: {input_path}")

    df = pd.read_csv(input_path, parse_dates=["timestamp"])
    if "timestamp" not in df.columns:
        raise ValueError("❌ Missing 'timestamp' column in raw.csv")

    result = compute_whale_signals(df)
    result.to_csv(os.path.join(output_dir, "whale_signal.csv"), index=False)
    print(f"✅ Whale signals saved to {output_dir}/whale_signal.csv")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--interval", type=str, default="15m")
    args = parser.parse_args()

    for sym in args.symbols:
        try:
            generate_whale_signal(symbol=sym, interval=args.interval)
        except Exception as e:
            print(f"❌ Error processing {sym}: {e}")