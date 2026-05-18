import pandas as pd
import numpy as np
import os
import sys
from ta.trend import EMAIndicator, MACD, ADXIndicator, IchimokuIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange, KeltnerChannel
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice, MFIIndicator

# === FORCE PROJECT ROOT ===
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

def add_technical_indicators(
    df: pd.DataFrame,
    symbol: str = "BTCUSDT",
    interval: str = "15m",
    save: bool = True,
    root: str = "data"
) -> pd.DataFrame:
    df = df.copy()
    print(f"📊 Adding ultimate indicators for {symbol} ({interval})...")

    # === [1] Validate Required OHLCV Columns ===
    required = ["open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"❌ Missing required column: {col}")

    # Ensure numeric types
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # === [2] Trend Indicators ===
    df["ema_12"] = EMAIndicator(close=df["close"], window=12).ema_indicator()
    df["ema_26"] = EMAIndicator(close=df["close"], window=26).ema_indicator()
    df["ema_50"] = EMAIndicator(close=df["close"], window=50).ema_indicator()
    df["ema_200"] = EMAIndicator(close=df["close"], window=200).ema_indicator()

    # ADX / DMI
    adx = ADXIndicator(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["adx"] = adx.adx()
    df["adx_pos"] = adx.adx_pos()
    df["adx_neg"] = adx.adx_neg()

    # Ichimoku
    ichi = IchimokuIndicator(high=df["high"], low=df["low"], window1=9, window2=26, window3=52)
    df["ichi_a"] = ichi.ichimoku_a()
    df["ichi_b"] = ichi.ichimoku_b()
    df["ichi_base"] = ichi.ichimoku_base_line()
    df["ichi_conv"] = ichi.ichimoku_conversion_line()

    # === [3] Momentum Indicators ===
    df["rsi_14"] = RSIIndicator(close=df["close"], window=14).rsi()
    df["mfi_14"] = MFIIndicator(high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=14).money_flow_index()
    
    stoch = StochasticOscillator(high=df["high"], low=df["low"], close=df["close"], window=14, smooth_window=3)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # === [4] MACD ===
    macd = MACD(close=df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    # === [5] Volatility Indicators ===
    bb = BollingerBands(close=df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = bb.bollinger_wband()
    df["bb_percent"] = bb.bollinger_pband()

    kc = KeltnerChannel(high=df["high"], low=df["low"], close=df["close"], window=20, window_atr=10)
    df["kc_upper"] = kc.keltner_channel_hband()
    df["kc_lower"] = kc.keltner_channel_lband()
    df["kc_middle"] = kc.keltner_channel_mband()

    df["atr_14"] = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14).average_true_range()

    # === [6] Volume & Liquidity ===
    df["obv"] = OnBalanceVolumeIndicator(close=df["close"], volume=df["volume"]).on_balance_volume()
    df["vwap"] = VolumeWeightedAveragePrice(high=df["high"], low=df["low"], close=df["close"], volume=df["volume"], window=14).volume_weighted_average_price()
    df["volume_per_range"] = df["volume"] / (df["high"] - df["low"] + 1e-9)

    # === [7] Returns & Lags ===
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    for lag in [1, 2, 3, 5]:
        df[f"lag_return_{lag}"] = df["log_return"].shift(lag)

    # === [8] Rolling Z-Scores (Normalization) ===
    for window in [20, 50]:
        mean = df["close"].rolling(window).mean()
        std = df["close"].rolling(window).std()
        df[f"zscore_{window}"] = (df["close"] - mean) / (std + 1e-9)

    # === [9] Time-Based Features (Cyclical) ===
    if "timestamp" in df.columns:
        dt = pd.to_datetime(df["timestamp"])
    else:
        dt = pd.to_datetime(df.index)
        
    df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    df["day_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)

    # === [10] Final Cleanup ===
    # Drop rows with NaNs caused by indicators (e.g. EMA 200 needs 200 rows)
    initial_len = len(df)
    df.dropna(inplace=True)
    print(f"🧹 Cleaned {initial_len - len(df)} rows with NaNs. Remaining: {len(df)}")

    # === [11] Save ===
    if save:
        symbol_clean = symbol.replace("/", "")
        save_dir = os.path.join(root, symbol_clean, interval)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "indicators.parquet")
        df.to_parquet(save_path, index=False)
        print(f"💾 Saved → {save_path}")

    return df


# === ✅ Run for all TFs (Main Entry Point) ===
if __name__ == "__main__":
    symbol = "BTCUSDT"
    root = "data"
    tfs = ["15m", "1h", "4h", "1d"]

    for tf in tfs:
        raw_path = os.path.join(root, symbol, tf, "raw.parquet")
        if not os.path.exists(raw_path):
            print(f"[⚠️] Skipping {tf} — raw file not found at {raw_path}")
            continue

        try:
            df = pd.read_parquet(raw_path)
            add_technical_indicators(df, symbol=symbol, interval=tf, save=True, root=root)
        except Exception as e:
            print(f"[❌] Failed to process {symbol}-{tf}: {e}")
