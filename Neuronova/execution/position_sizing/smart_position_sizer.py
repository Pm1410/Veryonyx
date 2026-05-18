import numpy as np
import pandas as pd

# === CONFIG ===
MAX_SIZE = 1.0
MIN_SIZE = 0.05
VOL_WINDOW = 20

# Weighting each dimension: confidence, volatility, reward-risk
CONFIDENCE_WEIGHT = 0.4
VOLATILITY_WEIGHT = 0.3
RR_WEIGHT = 0.3


# === 1. Confidence-Based Sizing ===
def size_from_confidence(confidence: float, min_conf: float = 0.33, max_conf: float = 0.9) -> float:
    """
    Normalize model softmax confidence to [0, 1]
    """
    confidence = np.clip(confidence, min_conf, max_conf)
    return (confidence - min_conf) / (max_conf - min_conf)


# === 2. Volatility-Based Sizing ===
def size_from_volatility(close_prices: pd.Series, method: str = "percent", low_thresh: float = 0.01, high_thresh: float = 0.05) -> float:
    """
    Compute volatility sensitivity for position sizing.
    Lower volatility → larger size, and vice versa.
    """
    if len(close_prices) < VOL_WINDOW:
        return 0.5  # neutral fallback

    if method == "percent":
        returns = close_prices.pct_change().dropna()
    else:
        returns = np.log(close_prices / close_prices.shift(1)).dropna()

    vol = returns.rolling(window=VOL_WINDOW).std().iloc[-1]

    if pd.isna(vol):
        return 0.5

    if vol <= low_thresh:
        return 1.0
    elif vol >= high_thresh:
        return 0.0
    else:
        return 1.0 - (vol - low_thresh) / (high_thresh - low_thresh)


# === 3. TP/SL Ratio-Based Sizing ===
def size_from_rr(tp: float, sl: float, min_rr: float = 1.0, max_rr: float = 5.0) -> float:
    """
    Normalize reward-risk (TP/SL) ratio to [0, 1]
    """
    if sl <= 0 or tp <= 0:
        return 0.0
    rr = tp / sl
    rr = np.clip(rr, min_rr, max_rr)
    return (rr - min_rr) / (max_rr - min_rr)


# === 4. Final Combined Smart Sizing ===
def get_smart_position_size(
    confidence: float,
    close_prices: pd.Series,
    tp: float,
    sl: float,
    method: str = "percent",
    clip: bool = True
) -> float:
    """
    Compute the final position size based on:
    - model confidence
    - TP/SL reward-risk ratio
    - historical volatility of the asset

    Returns:
        float: scaled position size ∈ [MIN_SIZE, MAX_SIZE]
    """

    conf_size = size_from_confidence(confidence)
    vol_size = size_from_volatility(close_prices, method=method)
    rr_size = size_from_rr(tp, sl)

    weighted = (
        CONFIDENCE_WEIGHT * conf_size +
        VOLATILITY_WEIGHT * vol_size +
        RR_WEIGHT * rr_size
    )

    final_size = MIN_SIZE + (MAX_SIZE - MIN_SIZE) * weighted

    if clip:
        final_size = float(np.clip(final_size, MIN_SIZE, MAX_SIZE))

    return round(final_size, 4)
