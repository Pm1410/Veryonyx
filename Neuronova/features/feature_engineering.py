# === build_all_features.py ===

import pandas as pd
import numpy as np
import os
import sys

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.indicators import add_technical_indicators
from features.realtime_features import RealTimeFeatureExtractor
from features.orderbook_microstructure import extract_orderbook_features
from features.volatility_regime_detector import detect_volatility_regime
from features.latent_regime_encoder import train_and_save_regime_model
from features.world_macro_fetcher import fetch_macro_data
from features.generate_232_mtf_features import generate_232_mtf

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def build_all_features(
    df: pd.DataFrame,
    orderbook_df: pd.DataFrame = None,
    symbol: str = "BTCUSDT",
    timeframe: str = "15m",
    macro_data: pd.DataFrame = None,
    save_root: str = "data"
) -> pd.DataFrame:

    if df.empty:
        raise ValueError(f"[✘] OHLCV data is empty for {symbol} {timeframe}")

    df = df.copy()
    df["symbol"] = symbol
    df["timeframe"] = timeframe
    
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # === [1] Generate technical indicators for all timeframes ===
    # This step ensures that lower/higher TF indicators are available for MTF features
    all_tfs = ["15m", "1h", "4h", "1d"]
    for tf in all_tfs:
        tf_path = os.path.join(save_root, symbol, tf, "raw.parquet")
        if not os.path.exists(tf_path):
            print(f"[⚠️] Skipping TF {tf} — raw file not found at {tf_path}")
            continue
        try:
            tf_df = pd.read_parquet(tf_path)
            add_technical_indicators(tf_df, symbol=symbol, interval=tf, save=True, root=save_root)
        except Exception as e:
            print(f"[⚠️] Failed to compute/save indicators for {symbol}-{tf}: {e}")

    # === [2] Generate 232-D MTF feature matrix ===
    try:
        print(f"🧬 Generating 232-MTF matrix for {symbol}...")
        df = generate_232_mtf(symbol=symbol, base_tf=timeframe)
    except Exception as e:
        print(f"[⚠] 232-MTF generation error: {e}")
        # If MTF fails, we still have the base indicators from step 1
        pass

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    # === [3] Funding Rate Integration ===
    funding_path = os.path.join(save_root, symbol, "funding", "funding_history.parquet")
    if os.path.exists(funding_path):
        try:
            print(f"💸 Integrating funding rates for {symbol}...")
            funding_df = pd.read_parquet(funding_path)
            funding_df["timestamp"] = pd.to_datetime(funding_df["timestamp"])
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                funding_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
        except Exception as e:
            print(f"[⚠] Funding rate merge error: {e}")

    # === [4] Real-time Microstructure Features ===
    try:
        print(f"📡 Extracting realtime microstructure features...")
        if isinstance(RealTimeFeatureExtractor, type):
            extractor = RealTimeFeatureExtractor()
            df = extractor.extract_features_from_df(df)
        else:
            df = RealTimeFeatureExtractor(df)
    except Exception as e:
        print(f"[⚠] Realtime feature error: {e}")

    # === [5] Orderbook Microstructure ===
    if orderbook_df is not None and not orderbook_df.empty:
        try:
            print(f"📚 Merging orderbook features...")
            orderbook_df["timestamp"] = pd.to_datetime(orderbook_df["timestamp"])
            ob_features = extract_orderbook_features(orderbook_df.sort_values("timestamp"))
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                ob_features.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
        except Exception as e:
            print(f"[⚠] Orderbook feature error: {e}")

    # === [6] Volatility Regime Detection ===
    try:
        print(f"📈 Detecting volatility regimes...")
        df = detect_volatility_regime(df, n_regimes=3, use_atr=True)
    except Exception as e:
        print(f"[⚠] Volatility regime error: {e}")

    # === [7] Latent Regime Encoding ===
    try:
        print(f"🧠 Encoding latent market states...")
        df = train_and_save_regime_model(df, n_latent_features=5, n_states=3)
    except Exception as e:
        print(f"[⚠] Latent state error: {e}")

    # === [8] Macro Data Merge ===
    if macro_data is not None and not macro_data.empty:
        try:
            print(f"🌍 Merging macro data...")
            macro_data["timestamp"] = pd.to_datetime(macro_data["timestamp"])
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                macro_data.sort_values("timestamp"),
                on="timestamp",
                direction="backward"
            )
        except Exception as e:
            print(f"[⚠] Macro merge error: {e}")

    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"✅ Ultimate features built for {symbol} ({timeframe}) | Rows: {len(df)} | Final Dim: {df.shape[1]}")

    # === [9] Save Final Feature-Enriched Data ===
    final_save_path = os.path.join(save_root, symbol, timeframe, "indicators_mtf.parquet")
    df.to_parquet(final_save_path, index=False)
    print(f"💾 Saved → {final_save_path}")

    return df


# === Entry Point for Manual Testing ===
if __name__ == "__main__":
    try:
        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
        tf = "15m"
        for sym in symbols:
            raw_path = os.path.normpath(f"data/{sym}/{tf}/raw.parquet")
            if not os.path.exists(raw_path):
                print(f"[❌] Missing raw.parquet for {sym}")
                continue

            df = pd.read_parquet(raw_path)
            build_all_features(df, symbol=sym, timeframe=tf)

    except Exception as e:
        print(f"❌ Failed to run feature_engineering: {e}")
