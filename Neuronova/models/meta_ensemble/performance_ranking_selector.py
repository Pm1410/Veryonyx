import numpy as np
from utils.performance_tracker import get_model_metrics
from regime_shift.detect_market_regime import get_current_regime

# === Config ===
METRICS_USED = ["accuracy", "sharpe", "drawdown"]  # weights must be defined
METRIC_WEIGHTS = {"accuracy": 0.5, "sharpe": 0.4, "drawdown": -0.1}
REGIME_SENSITIVE = True
TOP_N_MODELS = 3


# === Core Function ===
def rank_and_select_models(all_models: list) -> list:
    """
    Rank all models using weighted metrics and select top-N.

    Args:
        all_models (list): e.g. ["lgbm", "lstm", "transformer", "ppo"]

    Returns:
        list of top-N model names
    """
    regime = get_current_regime() if REGIME_SENSITIVE else "all"

    scores = {}
    for model in all_models:
        total_score = 0.0
        for metric in METRICS_USED:
            metric_value = get_model_metrics(model, regime, metric)
            weight = METRIC_WEIGHTS.get(metric, 0.0)
            total_score += metric_value * weight
        scores[model] = total_score

    # Sort and select
    ranked_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_models = [m[0] for m in ranked_models[:TOP_N_MODELS]]

    return top_models
