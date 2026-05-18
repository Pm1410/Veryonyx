import numpy as np
import pandas as pd

# === CONFIGURATION ===
MAX_SIZE = 1.0         # Full position at lowest volatility
MIN_SIZE = 0.2         # Minimum size at highest volatility
VOL_WINDOW = 20        # Candles used for rolling volatility
VOL_TYPE = "percent"   # "percent" or "log"

# Thresholds for scaling
LOW_VOL_THRESHOLD = 0.01    # 1% std → max position
HIGH_VOL_THRESHOLD = 0.05   # 5% std → min position


# === Volatility Computation ===
def compute_volatility(prices: pd.Series, method: str = "percent") -> float:
    """
    Computes rolling volatility (std dev) over recent price returns.
    
    Args:
        prices (pd.Series): Close prices
        method (str): 'percent' or 'log' returns

    Returns:
        float: volatility estimate
    """
    if len(prices) < VOL_WINDOW + 1:
        return np.nan  # Not enough data

    if method == "percent":
        returns = prices.pct_change().dropna()
    elif method == "log":
        returns = np.log(prices / prices.shift(1)).dropna()
    else:
        raise ValueError("Unknown volatility method")

    vol = returns.rolling(window=VOL_WINDOW).std().iloc[-1]
    return float(vol) if not np.isnan(vol) else 0.0


# === Volatility → Position Size Scaling ===
def scale_vol_to_size(vol: float,
                      low_thresh: float = LOW_VOL_THRESHOLD,
                      high_thresh: float = HIGH_VOL_THRESHOLD) -> float:
    """
    Convert volatility level to position size (inverse logic).
    
    Args:
        vol (float): estimated volatility

    Returns:
        float: position size ∈ [MIN_SIZE, MAX_SIZE]
    """
    if np.isnan(vol) or vol <= low_thresh:
        return MAX_SIZE
    elif vol >= high_thresh:
        return MIN_SIZE
    else:
        scale = (vol - low_thresh) / (high_thresh - low_thresh)
        return float(MAX_SIZE - scale * (MAX_SIZE - MIN_SIZE))


# === Wrapper Function ===
def size_from_volatility(close_prices: pd.Series,
                         method: str = "percent",
                         low_thresh: float = LOW_VOL_THRESHOLD,
                         high_thresh: float = HIGH_VOL_THRESHOLD) -> float:
    """
    Full wrapper for Neuronova — calculates volatility-based position size.

    Args:
        close_prices (pd.Series): Closing price history
        method (str): Type of return calculation

    Returns:
        float: Position size ∈ [0.2, 1.0]
    """
    vol = compute_volatility(close_prices, method=method)
    return scale_vol_to_size(vol, low_thresh, high_thresh)
