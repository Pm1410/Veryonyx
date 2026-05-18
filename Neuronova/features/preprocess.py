import os
import sys
import pandas as pd
import argparse
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

# === Neuronova Root Fix ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# === Local Imports ===
from labeling.label_all_features import add_all_labels
from world_macro_fetcher import fetch_macro_data

# === CONFIGURATION ===
DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
TIMEFRAMES = ["15m"]

# These features must exist in indicators_mtf.csv before normalization
NUMERIC_FEATURES = [
    "spread", "orderbook_imbalance", "mid_price",
    "top3_vs_total_bid", "top3_vs_total_ask",
    "depth_concentration_bid", "depth_concentration_ask",
    "bid_skewness", "ask_skewness",
    "bid_liquidity_slope", "ask_liquidity_slope",
    "imbalance_momentum", "volatility_metric"
]


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize selected numeric features using StandardScaler.
    """
    df = df.copy()
    scaler = StandardScaler()
    existing = [col for col in NUMERIC_FEATURES if col in df.columns]
    df[existing] = scaler.fit_transform(df[existing])
    return df


def preprocess_symbol_tf(symbol: str, tf: str):
    """
    Load indicators_mtf.csv, merge macro, add labels, normalize and save.
    """
    input_path = os.path.join(DATA_FOLDER, symbol, tf, "indicators_mtf.csv")
    labelled_path = os.path.join(DATA_FOLDER, symbol, tf, "labelled.csv")
    normalized_path = os.path.join(DATA_FOLDER, symbol, tf, "normalized.csv")

    if not os.path.exists(input_path):
        print(f"❌ File not found: {input_path}")
        return

    try:
        df = pd.read_csv(input_path, parse_dates=["timestamp"])

        # === Fetch and Merge Macro ===
        macro_path = os.path.join(DATA_FOLDER, "macro")
        macro_df = fetch_macro_data(macro_path)
        if macro_df is not None and not macro_df.empty:
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                macro_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )

        # === Add All Labels ===
        df_labeled = add_all_labels(df)
        df_labeled.to_csv(labelled_path, index=False)

        # === Normalize Key Features ===
        df_norm = normalize_df(df_labeled)
        df_norm.to_csv(normalized_path, index=False)

        print(f"✅ Preprocessed: {symbol}-{tf} | Rows: {len(df)}")

    except Exception as e:
        print(f"❌ Failed to preprocess {symbol}-{tf}: {e}")


def preprocess_all(symbols, timeframes):
    """
    Parallel preprocessing for all symbol-TF pairs.
    """
    print("🚀 Starting Parallel Preprocessing...")
    Parallel(n_jobs=-1)(
        delayed(preprocess_symbol_tf)(symbol, tf)
        for symbol in symbols for tf in timeframes
    )
    print("🏁 All preprocessing complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Neuronova Preprocessor")
    parser.add_argument("--symbol", type=str, help="Run for a single symbol")
    parser.add_argument("--tf", type=str, help="Run for a single timeframe")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.symbol and args.tf:
        preprocess_symbol_tf(args.symbol, args.tf)
    else:
        preprocess_all(SYMBOLS, TIMEFRAMES)
