import numpy as np
import pandas as pd
from collections import defaultdict
from utils.performance_tracker import get_model_metrics
from regime_shift.detect_market_regime import get_current_regime

# === Config ===
ROLLING_WINDOW = 100  # trades
MIN_WEIGHT = 0.05
MAX_WEIGHT = 0.6
REGIME_ROUTING = True
METRIC_USED = "accuracy"  # or "sharpe", "pnl"

# === Internal State ===
rolling_metrics = defaultdict(list)  # model → list of metrics

# === Dynamic Model Weight Calculation ===
def compute_rolling_weights(metric_data: dict) -> dict:
    scores = {}
    for model, metrics in metric_data.items():
        recent = metrics[-ROLLING_WINDOW:] if len(metrics) >= ROLLING_WINDOW else metrics
        if not recent:
            continue
        avg_metric = np.mean(recent)
        scores[model] = avg_metric

    # Normalize to [MIN_WEIGHT, MAX_WEIGHT]
    total = sum(scores.values()) or 1e-6
    normalized = {m: MIN_WEIGHT + (v / total) * (MAX_WEIGHT - MIN_WEIGHT) for m, v in scores.items()}
    return normalized

# === Blender Core ===
def rolling_model_blender(predictions: list) -> tuple:
    """
    Blend model predictions dynamically using rolling historical performance.

    Args:
        predictions (list): [
            {"model": "lgbm", "signal": 1, "confidence": 0.92, "timestamp": ...},
            {"model": "lstm", "signal": 0, "confidence": 0.81, "timestamp": ...},
            ...
        ]

    Returns:
        final_signal (int), weight_debug (dict)
    """
    regime = get_current_regime() if REGIME_ROUTING else "all"
    metric_data = {p["model"]: get_model_metrics(p["model"], regime, METRIC_USED) for p in predictions}
    dynamic_weights = compute_rolling_weights(metric_data)

    # Blend logic
    total_score = 0.0
    total_weight = 0.0
    contribs = {}

    for p in predictions:
        model = p["model"]
        signal = p["signal"]
        confidence = p.get("confidence", 1.0)

        weight = dynamic_weights.get(model, MIN_WEIGHT)
        final_weight = weight * confidence
        total_score += final_weight * signal
        total_weight += final_weight
        contribs[model] = final_weight

    avg_score = total_score / total_weight if total_weight > 0 else 0.0
    final_signal = 1 if avg_score > 0.33 else -1 if avg_score < -0.33 else 0

    return final_signal, {
        "avg_score": avg_score,
        "model_weights": dynamic_weights,
        "contributions": contribs,
        "regime": regime
    }
