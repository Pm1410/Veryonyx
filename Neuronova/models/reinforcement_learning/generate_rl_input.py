import os
import pandas as pd
import numpy as np

# === Config ===
ROOT = "Neuronova"
DATA_FOLDER = os.path.join(ROOT, "data/processed")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "DOTUSDT"]
TIMEFRAMES = ["15m", "1h"]
FILENAME = "live_rl_input.parquet"
MIN_ROWS_REQUIRED = 300

def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize all columns except timestamp using min-max scaling.
    """
    feature_cols = [col for col in df.columns if col not in ['timestamp']]
    norm_df = (df[feature_cols] - df[feature_cols].min()) / (df[feature_cols].max() - df[feature_cols].min() + 1e-9)
    norm_df = norm_df.fillna(0.0)
    return pd.concat([df[["timestamp"]], norm_df], axis=1)

def compute_reward(df: pd.DataFrame) -> pd.Series:
    """
    Compute reward proxy as next-step delta of volatility or fallback first feature.
    """
    if "mid_price_volatility" in df.columns:
        return df["mid_price_volatility"].shift(-1) - df["mid_price_volatility"]
    else:
        default_col = [col for col in df.columns if col not in ['timestamp']][0]
        return df[default_col].diff().shift(-1)

def load_rl_input_data(symbols=SYMBOLS, timeframes=TIMEFRAMES) -> dict:
    """
    Load and preprocess RL inputs for all symbols and timeframes.
    Returns: nested dict {symbol: {tf: df}} with normalized features and reward column.
    """
    rl_data = {}

    for symbol in symbols:
        rl_data[symbol] = {}

        for tf in timeframes:
            file_path = os.path.join(DATA_FOLDER, symbol, tf, FILENAME)

            if not os.path.exists(file_path):
                print(f"⚠️ Missing: {file_path}")
                continue

            try:
                df = pd.read_parquet(file_path)
                if df.empty or len(df) < MIN_ROWS_REQUIRED or len(df.columns) < 5:
                    print(f"⚠️ Skipping: {symbol}-{tf} due to insufficient data")
                    continue

                # Basic cleanup
                df = df.dropna().sort_values("timestamp").reset_index(drop=True)

                # Normalize features and compute reward
                norm_df = normalize_features(df)
                reward = compute_reward(df).rename("reward")
                norm_df["reward"] = reward

                # Final cleanup
                norm_df.dropna(inplace=True)
                rl_data[symbol][tf] = norm_df
                print(f"✅ Loaded: {symbol}-{tf} | Shape: {norm_df.shape}")

            except Exception as e:
                print(f"❌ Error processing {symbol}-{tf}: {e}")
                continue

        # Remove if symbol has no valid tf
        if not rl_data[symbol]:
            del rl_data[symbol]

    if not rl_data:
        raise RuntimeError("❌ No RL data could be loaded or processed.")

    return rl_data

# === CLI ===
if __name__ == "__main__":
    data = load_rl_input_data()
