import numpy as np
import pandas as pd

from tp_sl_ratio_based import size_from_rr
from confidence_based import compute_position_size as size_from_confidence_based
from volatility_based import size_from_volatility

# === MASTER CONFIG ===
MIN_SIZE = 0.05
MAX_SIZE = 1.0

DEFAULT_WEIGHTS = {
    "confidence": 0.4,
    "volatility": 0.3,
    "rr_ratio": 0.3
}


def hybrid_position_size(probabilities: np.ndarray,
                         close_prices: pd.Series,
                         tp: float,
                         sl: float,
                         regime: str = None,
                         method: str = "adaptive",
                         weights: dict = None) -> float:
    """
    Computes a hybrid position size using confidence, volatility, and risk-reward.

    Args:
        probabilities (np.ndarray): Softmax output of classification model
        close_prices (pd.Series): Recent close prices for volatility calc
        tp (float): Take profit target
        sl (float): Stop loss level
        regime (str): Optional 'trend' or 'chop' regime for boosting
        method (str): Position sizing method: ['confidence', 'entropy', 'hybrid', 'adaptive']
        weights (dict): Custom weights for [confidence, volatility, rr_ratio]

    Returns:
        float: Final scaled position size ∈ [0.05, 1.0]
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    # === Step 1: Individual signals ===
    conf_size = size_from_confidence_based(
        probabilities,
        method=method,
        meta_info={
            "risk_reward": tp / (sl + 1e-9),
            "regime": regime
        }
    )

    vol_size = size_from_volatility(close_prices, method="percent")
    rr_size = size_from_rr(tp, sl)

    # === Step 2: Weighted average ===
    weighted_sum = (
        weights["confidence"] * conf_size +
        weights["volatility"] * vol_size +
        weights["rr_ratio"] * rr_size
    )

    # === Step 3: Clamp
    final_size = np.clip(weighted_sum, MIN_SIZE, MAX_SIZE)
    return round(float(final_size), 4)


# === Quick Test ===
if __name__ == "__main__":
    probs = np.array([0.1, 0.2, 0.7])   # softmax output
    prices = pd.Series([100, 102, 101, 103, 104, 105])
    tp = 3.0
    sl = 1.0
    size = hybrid_position_size(probs, prices, tp, sl, regime="trend")
    print("📏 Final Hybrid Position Size:", size)
