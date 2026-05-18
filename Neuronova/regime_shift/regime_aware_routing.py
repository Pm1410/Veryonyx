import numpy as np
import pandas as pd
import yaml
import os

# === Default Regime Tag Map ===
REGIME_TAGS = {
    0: "bear",
    1: "bull",
    2: "volatile",
    3: "sideways"
}

# === Default Hardcoded Config (Fallback) ===
DEFAULT_ROUTING = {
    "bear": {
        "strategy": "mean_reversion",
        "weights": {"ml": 0.6, "rl": 0.4},
        "tp": 0.5,
        "sl": 0.4,
        "scale": 0.7
    },
    "bull": {
        "strategy": "trend_following",
        "weights": {"ml": 0.4, "rl": 0.6},
        "tp": 1.0,
        "sl": 0.6,
        "scale": 1.0
    },
    "volatile": {
        "strategy": "high_volatility_scalping",
        "weights": {"ml": 0.3, "rl": 0.7},
        "tp": 0.6,
        "sl": 0.8,
        "scale": 0.5
    },
    "sideways": {
        "strategy": "do_nothing",
        "weights": {"ml": 0.0, "rl": 0.0},
        "tp": 0.0,
        "sl": 0.0,
        "scale": 0.0
    }
}

# === Load YAML Config if Available ===
def load_routing_config(config_path="Neuronova/config/regime_router_config.yaml"):
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)["regimes"]
    return DEFAULT_ROUTING

ROUTING_CONFIG = load_routing_config()


# === Core Routing Functions ===
def get_current_regime(latest_df: pd.DataFrame) -> tuple[int, str]:
    """Extract regime ID and semantic label from DataFrame."""
    if "regime_id" in latest_df.columns:
        regime_id = int(latest_df["regime_id"].iloc[-1])
    elif "regime" in latest_df.columns:
        regime_str = latest_df["regime"].iloc[-1]
        regime_id = {v: k for k, v in REGIME_TAGS.items()}.get(regime_str, -1)
    else:
        raise ValueError("No regime information in DataFrame.")

    regime_str = REGIME_TAGS.get(regime_id, "unknown")
    return regime_id, regime_str


def route_strategy(regime_name: str) -> str:
    return ROUTING_CONFIG.get(regime_name, {}).get("strategy", "default_strategy")


def get_model_weights(regime_name: str) -> dict:
    return ROUTING_CONFIG.get(regime_name, {}).get("weights", {"ml": 0.5, "rl": 0.5})


def get_tp_sl_buffer(regime_name: str) -> dict:
    return {
        "tp": ROUTING_CONFIG.get(regime_name, {}).get("tp", 0.5),
        "sl": ROUTING_CONFIG.get(regime_name, {}).get("sl", 0.5)
    }


def get_position_scale(regime_name: str) -> float:
    return ROUTING_CONFIG.get(regime_name, {}).get("scale", 1.0)


def regime_aware_decision(regime_name: str, ml_pred: float, rl_pred: float) -> float:
    weights = get_model_weights(regime_name)
    return weights["ml"] * ml_pred + weights["rl"] * rl_pred


# === Master Router ===
def inference_router(latest_df: pd.DataFrame,
                     ml_pred: float,
                     rl_pred: float,
                     explain: bool = False) -> dict:
    regime_id, regime_name = get_current_regime(latest_df)
    strategy = route_strategy(regime_name)
    weights = get_model_weights(regime_name)
    final_signal = weights["ml"] * ml_pred + weights["rl"] * rl_pred
    buffers = get_tp_sl_buffer(regime_name)
    scale = get_position_scale(regime_name)

    output = {
        "regime_id": regime_id,
        "regime": regime_name,
        "strategy": strategy,
        "final_signal": final_signal,
        "tp_buffer": buffers["tp"],
        "sl_buffer": buffers["sl"],
        "position_scale": scale
    }

    if explain:
        output.update({
            "ml_pred": ml_pred,
            "rl_pred": rl_pred,
            "ml_weight": weights["ml"],
            "rl_weight": weights["rl"]
        })

    return output


# === Test Hook ===
if __name__ == "__main__":
    dummy_df = pd.DataFrame({"regime_id": [0, 1, 1, 2, 3, 1]})
    ml_pred = 0.6
    rl_pred = 0.8

    output = inference_router(dummy_df, ml_pred, rl_pred, explain=True)
    print("🧠 Regime-Aware Routing Output:")
    for k, v in output.items():
        print(f"{k}: {v}")
