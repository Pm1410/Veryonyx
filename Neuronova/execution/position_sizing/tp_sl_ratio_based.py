import numpy as np

# === CONFIGURATION ===
MIN_RR = 1.0         # Minimum TP/SL ratio considered meaningful
MAX_RR = 5.0         # Maximum RR ratio before saturation
SCALE_MIN = 0.0      # Minimum output position size fraction
SCALE_MAX = 1.0      # Maximum output position size fraction
EPSILON = 1e-6       # For SL safety (division protection)

# === Reward-Risk Ratio Computation ===
def compute_rr(tp: float, sl: float, eps: float = EPSILON) -> float:
    """
    Compute the reward-to-risk ratio.
    
    Args:
        tp (float): Take-profit in % terms (e.g., 0.02 for +2%)
        sl (float): Stop-loss in % terms (e.g., 0.01 for -1%)

    Returns:
        float: Reward:Risk ratio
    """
    sl = max(sl, eps)
    tp = max(tp, 0.0)
    return tp / sl


# === Normalized Position Size from R:R ===
def size_from_rr(tp: float, sl: float,
                 min_rr: float = MIN_RR,
                 max_rr: float = MAX_RR) -> float:
    """
    Convert reward: risk ratio into a normalized position size ∈ [0, 1].

    Args:
        tp (float): Take-profit % (e.g. 0.015 = +1.5%)
        sl (float): Stop-loss % (e.g. 0.007 = -0.7%)

    Returns:
        float: Scaled position size (0.0 = avoid trade, 1.0 = full conviction)
    """
    rr = compute_rr(tp, sl)
    rr_clipped = np.clip(rr, min_rr, max_rr)

    # Normalize linearly to 0–1
    scaled = (rr_clipped - min_rr) / (max_rr - min_rr)
    size = SCALE_MIN + scaled * (SCALE_MAX - SCALE_MIN)

    return float(np.clip(size, SCALE_MIN, SCALE_MAX))
