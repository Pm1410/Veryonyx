import pandas as pd
from typing import List
import os
import sys

from features.indicators import add_technical_indicators






# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def load_higher_tf_data(symbol: str, timeframe: str, base_dir: str = os.path.join(PROJECT_ROOT, "data")) -> pd.DataFrame:
    """
    Loads higher timeframe OHLCV data for a specific symbol.
    Returns a DataFrame with timestamp parsed and sorted.
    """
    filename = f"{symbol}/{timeframe}/indicators.parquet"
    path = os.path.join(base_dir, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Missing higher timeframe file: {path}")

    df = pd.read_parquet(path)
    if "timestamp" not in df.columns:
        raise ValueError(f"❌ Missing 'timestamp' column in {filename}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").dropna()
    return df


def rename_columns_with_tf(df: pd.DataFrame, tf: str, exclude: List[str] = ["timestamp"]) -> pd.DataFrame:
    """
    Renames all columns in df (except timestamp) with a _<tf> suffix.
    """
    return df.rename(columns={col: f"{col}_{tf}" for col in df.columns if col not in exclude})


# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def add_multi_timeframe_features(
    df_base: pd.DataFrame,
    symbol: str,
    timeframe: str = "15m",  # ✅ added for consistency with caller
    higher_timeframes: List[str] = ["1h", "4h", "1d"],
    base_dir: str = os.path.join(PROJECT_ROOT, "data")
) -> pd.DataFrame:
    """
    Adds multi-timeframe (MTF) indicators from higher TFs into the base dataframe.

    Params:
    - df_base: Base timeframe DataFrame (e.g., 15m)
    - symbol: Trading symbol (e.g., BTCUSDT)
    - timeframe: Base timeframe (used for logging)
    - higher_timeframes: List of TFs to merge (e.g., ["1h", "4h"])
    - base_dir: Folder where processed OHLCV CSVs are saved

    Returns:
    - df_base with additional MTF columns merged by timestamp
    """
    df_base = df_base.copy()
    df_base["timestamp"] = pd.to_datetime(df_base["timestamp"])
    df_base = df_base.sort_values("timestamp")

    for tf in higher_timeframes:
        try:
            # Load and compute indicators for higher timeframe
            df_higher = load_higher_tf_data(symbol, tf, base_dir=base_dir)
            df_higher = add_technical_indicators(df_higher)
            df_higher = rename_columns_with_tf(df_higher, tf)

            # --- CRITICAL LEAKAGE FIX ---
            # Binance timestamps are the candle OPEN time.
            # A 4h candle at 08:00 closes at 12:00. If we merge backward by open time,
            # a 15m candle at 08:15 will see the whole 4h candle's future data.
            # We must shift the timestamp forward by the duration of the candle
            # so it is only available AFTER it closes.
            df_higher["timestamp"] = df_higher["timestamp"] + pd.to_timedelta(tf)

            # Merge with base timeframe
            df_base = pd.merge_asof(
                df_base,
                df_higher,
                on="timestamp",
                direction="backward",
                tolerance=pd.Timedelta("7D")  # prevent stale merges
            )
        except Exception as e:
            print(f"[⚠️] Failed MTF merge for {symbol}-{tf}: {e}")

    print(f"[📐] ✅ Added MTF features to {symbol} | Base TF: {timeframe} | MTFs: {higher_timeframes}")
    return df_base
