import numpy as np
import pandas as pd
from tp_sl_ratio_based import size_from_rr
from confidence_based import size_from_confidence
from volatility_based import size_from_volatility

# === CONFIGURATION ===
MAX_SIZE = 1.0
MIN_SIZE = 0.05

WEIGHTS = {
    "confidence": 0.4,
    "volatility": 0.3,
    "rr_ratio": 0.3,
    # "trend": 0.0  # Optional future hook
}

def get_hybrid_position_size(
    confidence: float,
    tp: float,
    sl: float,
    close_prices: pd.Series,
    method: str = "percent",
    trend_boost: float = 1.0,
    clip_output: bool = True
) -> float:
    """
    Hybrid dynamic position sizing logic combining:
    - Model confidence
    - TP/SL ratio
    - Market volatility
    - Optional regime multiplier

    Returns:
        float: Position size in [MIN_SIZE, MAX_SIZE]
    """

    # === Component 1: confidence-based sizing
    conf_size = size_from_confidence(confidence)  # ∈ [0,1]

    # === Component 2: volatility-based sizing
    vol_size = size_from_volatility(close_prices, method=method)  # ∈ [0,1]

    # === Component 3: TP/SL risk-reward sizing
    rr_size = size_from_rr(tp, sl)  # ∈ [0,1]

    # === Combine all
    weighted_size = (
        WEIGHTS["confidence"] * conf_size +
        WEIGHTS["volatility"] * vol_size +
        WEIGHTS["rr_ratio"] * rr_size
    )

    # === Apply regime/trend multiplier (optional)
    boosted = weighted_size * trend_boost

    # === Final scale to actual position sizing limits
    final_size = MIN_SIZE + (MAX_SIZE - MIN_SIZE) * boosted

    if clip_output:
        final_size = float(np.clip(final_size, MIN_SIZE, MAX_SIZE))

    return round(final_size, 4)
