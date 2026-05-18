import os
import pandas as pd
import numpy as np
from typing import Optional

def compute_ehp(
    df: pd.DataFrame,
    tp_col: str = "tp_price",
    sl_col: str = "sl_price",
    max_horizon: int = 100
) -> pd.DataFrame:
    """
    Compute Expected Holding Period (in bars) until TP or SL hit.

    Args:
        df: DataFrame containing 'close', 'high', 'low', tp and sl prices.
        tp_col: Column name for take profit price.
        sl_col: Column name for stop loss price.
        max_horizon: Max lookahead bars to scan.

    Returns:
        DataFrame with new 'ehp' column (expected holding period).
    """
    df = df.copy()
    ehp_list = []

    for idx in range(len(df)):
        close = df["close"].iloc[idx]
        tp = df[tp_col].iloc[idx]
        sl = df[sl_col].iloc[idx]
        future_highs = df["high"].iloc[idx+1 : idx+1+max_horizon].values
        future_lows = df["low"].iloc[idx+1 : idx+1+max_horizon].values

        hit_tp = np.where(future_highs >= tp)[0]
        hit_sl = np.where(future_lows <= sl)[0]

        tp_step = hit_tp[0] + 1 if len(hit_tp) > 0 else max_horizon
        sl_step = hit_sl[0] + 1 if len(hit_sl) > 0 else max_horizon

        ehp = min(tp_step, sl_step)
        ehp_list.append(ehp)

    df["ehp"] = ehp_list
    return df.iloc[:-max_horizon]  # Remove last rows with insufficient forward data

def generate_ehp_labels(
    symbol: str,
    interval: str,
    base_path: str = "Neuronova/data",
    tp_sl_file: Optional[str] = None,
    output_file: Optional[str] = None,
    max_horizon: int = 100
) -> pd.DataFrame:
    """
    Load TP/SL labeled data, compute EHP labels, and save to disk.

    Args:
        symbol: Trading symbol, e.g., "BTCUSDT"
        interval: Interval string, e.g., "15m"
        base_path: Base data directory
        tp_sl_file: Optional path to TP/SL labeled CSV (overrides default)
        output_file: Optional path to save EHP labels (overrides default)
        max_horizon: Maximum bars to look forward for hit detection

    Returns:
        DataFrame with EHP labels
    """
    if tp_sl_file is None:
        tp_sl_file = os.path.join(base_path, f"{symbol}_{interval}", "labelled_tp_sl.csv")
    if output_file is None:
        output_file = os.path.join(base_path, f"{symbol}_{interval}", "ehp_labels.csv")

    if not os.path.exists(tp_sl_file):
        print(f"❌ Missing TP/SL labeled data: {tp_sl_file}")
        return pd.DataFrame()

    df = pd.read_csv(tp_sl_file, parse_dates=["timestamp"], index_col="timestamp")
    df_ehp = compute_ehp(df, max_horizon=max_horizon)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df_ehp.to_csv(output_file)
    print(f"✅ EHP labels saved to {output_file} | Rows: {len(df_ehp)}")

    return df_ehp

if __name__ == "__main__":
    SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
               "DOGEUSDT", "ADAUSDT", "LINKUSDT", "DOTUSDT"]
    INTERVALS = ["15m", "1h"]

    for symbol in SYMBOLS:
        for interval in INTERVALS:
            generate_ehp_labels(symbol, interval)
