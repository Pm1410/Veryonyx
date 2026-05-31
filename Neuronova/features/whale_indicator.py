# Neuronova/features/whale_indicator.py

import os
import sys
import pandas as pd
import numpy as np

def compute_whale_signals(df: pd.DataFrame, window: int = 50, sigma_thresh: float = 3.0) -> pd.DataFrame:
    """
    Computes whale and microstructure features as specified in NEURONOVA_BLUEPRINT.md.
    Returns a dataframe with ['timestamp', 'whale_volume_zscore', 'whale_flag', 'tick_direction']
    """
    df = df.copy()
    signals = pd.DataFrame()
    signals["timestamp"] = df["timestamp"]

    if "volume" not in df.columns:
        signals["whale_volume_zscore"] = 0.0
        signals["whale_flag"] = 0
    else:
        # Z-score of volume vs rolling stats
        vol_mean = df["volume"].rolling(window=window, min_periods=1).mean()
        vol_std = df["volume"].rolling(window=window, min_periods=1).std().fillna(1e-9).replace(0, 1e-9)
        
        whale_z = (df["volume"] - vol_mean) / vol_std
        signals["whale_volume_zscore"] = whale_z.fillna(0.0).astype(np.float32)
        signals["whale_flag"] = (whale_z > sigma_thresh).astype(np.int8)

    # Tick direction (1 if close >= open, else -1)
    if "close" in df.columns and "open" in df.columns:
        signals["tick_direction"] = np.where(df["close"] >= df["open"], 1, -1).astype(np.int8)
    else:
        signals["tick_direction"] = 0

    return signals[["timestamp", "whale_volume_zscore", "whale_flag", "tick_direction"]]