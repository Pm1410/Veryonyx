# === generate_232_mtf.py ===

import os
import sys

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from features.indicators import add_technical_indicators
from features.multi_timeframe_features import rename_columns_with_tf, load_higher_tf_data

def generate_232_features_for_symbol(symbol: str, base_timeframe: str = "15m", root: str = os.path.join(PROJECT_ROOT, "data")) -> pd.DataFrame:
    """
    Builds a fixed 232-dimensional feature set across 4 timeframes for a given symbol.
    Assumes indicators.csv exists for each TF. Applies MTF merge and alignment.
    """

    # === [1] Load base TF indicator data ===
    base_path = os.path.join(root, symbol, base_timeframe, "indicators.parquet")
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Base timeframe file not found: {base_path}")

    df_base = pd.read_parquet(base_path)
    df_base = df_base.sort_values("timestamp").dropna()

    # === [1.5] Load and Merge FinBERT Sentiment score ===
    sentiment_path = os.path.join(root, "macro", "sentiment_score.csv")
    if os.path.exists(sentiment_path):
        try:
            df_sent = pd.read_csv(sentiment_path)
            df_sent["timestamp"] = pd.to_datetime(df_sent["timestamp"])
            # Ensure df_base timestamp is datetime type
            df_base["timestamp"] = pd.to_datetime(df_base["timestamp"])
            df_base = pd.merge_asof(
                df_base.sort_values("timestamp"),
                df_sent.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
            # Check if 'value' column was added and rename it
            if "value" in df_base.columns:
                df_base = df_base.rename(columns={"value": "sentiment_score"})
            print(f"🧠 Successfully merged sentiment feature for {symbol}")
        except Exception as e:
            print(f"[⚠️] Failed to merge sentiment in MTF: {e}")

    # === [2] Load higher TFs ===
    higher_tfs = ["1h", "4h", "1d"]
    for tf in higher_tfs:
        try:
            df_higher = load_higher_tf_data(symbol, tf, base_dir=root)
            df_higher = rename_columns_with_tf(df_higher, tf)
            # --- CRITICAL LEAKAGE FIX ---
            # Shift higher TF timestamp forward by its duration so it only matches AFTER the candle closes
            df_higher["timestamp"] = df_higher["timestamp"] + pd.to_timedelta(tf)

            df_base = pd.merge_asof(
                df_base,
                df_higher,
                on="timestamp",
                direction="backward",
                tolerance=pd.Timedelta("7D")
            )
        except Exception as e:
            print(f"[⚠] Skipped {tf} for {symbol}: {e}")

    df_base.dropna(inplace=True)
    df_base.reset_index(drop=True, inplace=True)

    # === [3] Trim or pad to exactly 232 features ===
    final_df = df_base.copy()
    final_df = final_df.sort_values("timestamp")
    all_features = [col for col in final_df.columns if col != "timestamp"]

    if len(all_features) > 232:
        selected = all_features[:232]
    elif len(all_features) < 232:
        pad_cols = [f"pad_{i}" for i in range(232 - len(all_features))]
        for pad in pad_cols:
            final_df[pad] = 0
        selected = all_features + pad_cols
    else:
        selected = all_features

    final_df = final_df[["timestamp"] + selected]

    print(f"✅ Generated 232D feature matrix for {symbol} | Dim: {len(selected)} | Rows: {len(final_df)}")
    return final_df


def generate_232_mtf(symbol: str, base_tf: str = "15m", root: str = os.path.join(PROJECT_ROOT, "data")) -> pd.DataFrame:
    return generate_232_features_for_symbol(symbol=symbol, base_timeframe=base_tf, root=root)


# === For testing ===
if __name__ == "__main__":
    df = generate_232_mtf("BTCUSDT", base_tf="15m")
    print(df.head())
