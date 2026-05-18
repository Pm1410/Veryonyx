import numpy as np
import pandas as pd
from utils.performance_tracker import get_model_accuracy
from regime_shift.detect_market_regime import get_current_regime
from explainability.shap_feature_importance import get_model_shap_score
from sltp.predict_tp_sl_confidence import get_tp_sl_confidence

# === Config ===
BASE_MODEL_WEIGHTS = {
    "lgbm": 0.25,
    "lstm": 0.25,
    "transformer": 0.25,
    "ppo": 0.25
}
TIME_DECAY_ALPHA = 0.97
REGIME_WEIGHT_MAP = {
    "low_vol": {"lgbm": 0.4, "lstm": 0.2, "transformer": 0.3, "ppo": 0.1},
    "mid_vol": BASE_MODEL_WEIGHTS,
    "high_vol": {"lgbm": 0.1, "lstm": 0.2, "transformer": 0.3, "ppo": 0.4},
}

# === Core ===
def time_weighted_ensemble(predictions: list, strategy="soft"):
    """
    Upgraded time-weighted ensemble combining model signal, confidence, accuracy, regime & SL/TP fusion.

    Args:
        predictions (list): list of model outputs
        strategy (str): "soft" or "hard"

    Returns:
        final_signal (int), details (dict)
    """
    now = max(p["timestamp"] for p in predictions)
    regime = get_current_regime()  # e.g., "low_vol"

    model_scores = {}
    final_contribs = {}

    for pred in predictions:
        model = pred["model"]
        signal = pred["signal"]
        confidence = pred.get("confidence", 1.0)
        timestamp = pred["timestamp"]

        # === Time Decay
        time_diff = (now - timestamp) / 1000
        decay_weight = TIME_DECAY_ALPHA ** time_diff

        # === Accuracy Weight
        acc_weight = get_model_accuracy(model)

        # === Regime Weight
        regime_weight = REGIME_WEIGHT_MAP.get(regime, BASE_MODEL_WEIGHTS).get(model, 0.1)

        # === SHAP / Attention Explainability
        shap_weight = get_model_shap_score(model, top_feature_only=True)

        # === SL/TP Fusion (confidence multiplier)
        tp_sl_weight = get_tp_sl_confidence(model)

        # === Final Model Weight
        total_weight = decay_weight * acc_weight * confidence * regime_weight * shap_weight * tp_sl_weight

        if model not in model_scores:
            model_scores[model] = {"score": 0.0, "weight": 0.0}
        model_scores[model]["score"] += signal * total_weight
        model_scores[model]["weight"] += total_weight

        final_contribs[model] = total_weight

    # === Final Averaged Score
    total_score = sum(val["score"] for val in model_scores.values())
    total_weight = sum(val["weight"] for val in model_scores.values())
    avg_score = total_score / total_weight if total_weight > 0 else 0.0

    # === Signal Decision
    if avg_score > 0.33:
        final_signal = 1
    elif avg_score < -0.33:
        final_signal = -1
    else:
        final_signal = 0

    return final_signal, {
        "avg_score": avg_score,
        "final_signal": final_signal,
        "model_contributions": final_contribs,
        "regime": regime
    }
