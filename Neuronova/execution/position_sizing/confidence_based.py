import numpy as np

# === CONFIGURATION ===
MAX_POSITION_SIZE = 1.0       # 100% of capital
MIN_POSITION_SIZE = 0.05      # 5% minimum allocation
MAX_ENTROPY = 1.5             # Soft cap on uncertainty
VOLATILITY_BOOST = 1.2        # Bonus during trends
RISK_SCALE = 0.5              # Fallback if no meta info

# === CORE UTILITIES ===

def softmax_confidence(probabilities: np.ndarray) -> float:
    """
    Compute the max softmax probability — model's confidence level.
    """
    return float(np.max(probabilities))


def entropy(probabilities: np.ndarray) -> float:
    """
    Shannon entropy: measure of uncertainty in the probability distribution.
    """
    probs = np.clip(probabilities, 1e-9, 1.0)
    return -np.sum(probs * np.log(probs))


def scale_confidence(conf: float, method: str = "linear") -> float:
    """
    Map softmax confidence → position size.
    """
    if method == "linear":
        return MIN_POSITION_SIZE + conf * (MAX_POSITION_SIZE - MIN_POSITION_SIZE)
    elif method == "square":
        return MIN_POSITION_SIZE + conf**2 * (MAX_POSITION_SIZE - MIN_POSITION_SIZE)
    return MAX_POSITION_SIZE


def scale_entropy(ent: float, max_entropy: float = MAX_ENTROPY) -> float:
    """
    Scale position size inversely with entropy (confidence).
    """
    if ent >= max_entropy:
        return MIN_POSITION_SIZE
    return MAX_POSITION_SIZE * (1 - ent / max_entropy)


def scale_risk_reward(risk_reward: float, clip: tuple = (0.5, 3.0)) -> float:
    """
    Convert R:R ratio into a scaling factor.
    """
    rr = np.clip(risk_reward, *clip)
    scaled = (rr - clip[0]) / (clip[1] - clip[0])
    return MIN_POSITION_SIZE + scaled * (MAX_POSITION_SIZE - MIN_POSITION_SIZE)


# === MASTER FUNCTION ===

def compute_position_size(
    probabilities: np.ndarray,
    method: str = "hybrid",
    entropy_weight: float = 0.5,
    meta_info: dict = None
) -> float:
    """
    Final master function for computing dynamic position size from classification output.

    Args:
        probabilities (np.ndarray): Softmax output from model
        method (str): ["confidence", "entropy", "hybrid", "adaptive"]
        entropy_weight (float): Blend ratio for hybrid/adaptive
        meta_info (dict): Additional modifiers:
            - "risk_reward": float (TP/SL ratio)
            - "regime": "trend" or "chop"

    Returns:
        float: Final position size ∈ [MIN_POSITION_SIZE, MAX_POSITION_SIZE]
    """
    conf = softmax_confidence(probabilities)
    ent = entropy(probabilities)

    size_conf = scale_confidence(conf)
    size_ent = scale_entropy(ent)
    size = MAX_POSITION_SIZE

    if method == "confidence":
        size = size_conf
    elif method == "entropy":
        size = size_ent
    elif method == "hybrid":
        size = entropy_weight * size_ent + (1 - entropy_weight) * size_conf
    elif method == "adaptive":
        size = entropy_weight * size_ent + (1 - entropy_weight) * size_conf

        # R:R scaling
        if meta_info and "risk_reward" in meta_info:
            rr_scale = scale_risk_reward(meta_info["risk_reward"])
            size *= rr_scale

        # Volatility regime logic
        if meta_info and meta_info.get("regime") == "trend":
            size *= VOLATILITY_BOOST

    return float(np.clip(size, MIN_POSITION_SIZE, MAX_POSITION_SIZE))
