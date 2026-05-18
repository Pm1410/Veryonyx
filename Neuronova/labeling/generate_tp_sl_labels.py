import os
import pandas as pd

def generate_tp_sl(
    df: pd.DataFrame,
    tp_ratio: float = 1.5,
    sl_ratio: float = 1.0,
    horizon: int = 20
) -> pd.DataFrame:
    """
    Generate TP/SL labels and related fields.
    """
    df = df.copy()

    df["tp_price"] = df["close"] * (1 + tp_ratio / 100)
    df["sl_price"] = df["close"] * (1 - sl_ratio / 100)

    forward_highs = df["high"].rolling(window=horizon, min_periods=1).max().shift(-1)
    forward_lows = df["low"].rolling(window=horizon, min_periods=1).min().shift(-1)

    df["tp_hit"] = forward_highs >= df["tp_price"]
    df["sl_hit"] = forward_lows <= df["sl_price"]

    df["hit_both"] = df["tp_hit"] & df["sl_hit"]
    df["target_hit"] = df["tp_hit"] & (~df["sl_hit"])
    df["stop_hit"] = df["sl_hit"] & (~df["tp_hit"])

    df["tp_return"] = (df["tp_price"] - df["close"]) / df["close"]
    df["sl_return"] = (df["sl_price"] - df["close"]) / df["close"]

    df = df.iloc[:-horizon]  # Remove tail rows to avoid lookahead bias
    return df


def generate_and_save_tp_sl_labels(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    base_path: str = "data",
    tp_ratio: float = 1.5,
    sl_ratio: float = 1.0,
    horizon: int = 20
) -> pd.DataFrame:
    """
    Generate and save TP/SL labels. Returns labeled DataFrame.

    Args:
        df: input DataFrame with OHLCV
        symbol: coin symbol
        interval: timeframe string (e.g. "15m")
        base_path: base directory for output
    """
    try:
        df_labeled = generate_tp_sl(df, tp_ratio=tp_ratio, sl_ratio=sl_ratio, horizon=horizon)
        out_path = os.path.join(base_path, symbol, interval, "tp_sl.parquet")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df_labeled.to_parquet(out_path)
        print(f"✅ Saved TP/SL labels: {out_path} | Rows: {len(df_labeled)}")
        return df_labeled
    except Exception as e:
        print(f"❌ Error generating TP/SL for {symbol} {interval}: {e}")
        return None


# Standalone test block (if running this script directly)
if __name__ == "__main__":
    SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "DOTUSDT"]
    INTERVALS = ["15m", "1h"]
    BASE_PATH = "data"

    for symbol in SYMBOLS:
        for interval in INTERVALS:
            try:
                in_path = os.path.join(BASE_PATH, symbol, interval, "raw.parquet")
                if not os.path.exists(in_path):
                    print(f"❌ Missing file: {in_path}")
                    continue

                df = pd.read_parquet(in_path)
                if "timestamp" in df.columns:
                    df.set_index("timestamp", inplace=True)
                generate_and_save_tp_sl_labels(df, symbol, interval, base_path=BASE_PATH)

            except Exception as e:
                print(f"❌ Failed for {symbol}-{interval}: {e}")
