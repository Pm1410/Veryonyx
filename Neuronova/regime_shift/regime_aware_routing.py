import numpy as np
import pandas as pd
import yaml
import os
from collections import deque

class RegimeRouter:
    """
    Regime-Specialist Router combining predictions from 10 specialists via
    soft-weighted voting based on rolling performance (Sharpe ratio) per regime.
    Includes cold-start fallback and transition-based Kelly capping.
    """
    def __init__(self, num_specialists=10, window_size=500, cold_start_min=50):
        self.num_specialists = num_specialists
        self.window_size = window_size
        self.cold_start_min = cold_start_min
        # Maps regime_id -> list of deques of length window_size (one deque per specialist)
        self.regime_buffers = {}

    def update_performance(self, regime_id: int, specialist_returns: np.ndarray):
        """
        Update the rolling window buffer for the given regime with returns/profits from each specialist.
        """
        if regime_id not in self.regime_buffers:
            self.regime_buffers[regime_id] = [deque(maxlen=self.window_size) for _ in range(self.num_specialists)]
        
        for i in range(self.num_specialists):
            self.regime_buffers[regime_id][i].append(float(specialist_returns[i]))

    def get_weights(self, regime_id: int) -> np.ndarray:
        """
        Computes softmax of recent Sharpe ratio in the given regime.
        Defaults to equal weights if the buffer has fewer than cold_start_min entries.
        """
        if regime_id not in self.regime_buffers:
            return np.ones(self.num_specialists) / self.num_specialists
            
        buffers = self.regime_buffers[regime_id]
        n_samples = len(buffers[0])
        
        if n_samples < self.cold_start_min:
            return np.ones(self.num_specialists) / self.num_specialists
            
        metrics = np.zeros(self.num_specialists)
        for i in range(self.num_specialists):
            history = np.array(buffers[i])
            mean_ret = np.mean(history)
            std_ret = np.std(history)
            # Compute Sharpe Ratio with safety epsilon
            sharpe = mean_ret / (std_ret + 1e-8)
            metrics[i] = sharpe
            
        # Stable Softmax
        exp_metrics = np.exp(metrics - np.max(metrics))
        weights = exp_metrics / np.sum(exp_metrics)
        return weights

    def route_kelly_cap(self, transition_prob: float, base_kelly: float) -> float:
        """
        Cap the maximum Kelly position size to max_kelly = 0.10 when HMM transition probability > 0.35.
        """
        if transition_prob > 0.35:
            return min(base_kelly, 0.10)
        return base_kelly

    def vote(self, regime_id: int, specialist_preds: np.ndarray) -> float:
        """
        Computes the soft-weighted prediction consensus.
        """
        weights = self.get_weights(regime_id)
        return float(np.dot(weights, specialist_preds))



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

    print("\n🔬 Testing RegimeRouter:")
    router = RegimeRouter(num_specialists=10, cold_start_min=5)
    
    # 1. Test Cold Start Fallback
    specialist_preds = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    weights_cold = router.get_weights(regime_id=1)
    print(f"Cold Start Weights (should be equal): {weights_cold}")
    assert np.allclose(weights_cold, 0.1), "Cold start should default to equal weights."
    
    # 2. Feed performance data and test convergence
    # Let's say Specialist 5 (index 4) and Specialist 8 (index 7) outperform others
    for _ in range(10):
        perf = np.random.normal(0.01, 0.01, size=10)
        perf[4] = 0.05  # Specialist 5 is great
        perf[7] = 0.04  # Specialist 8 is good
        router.update_performance(regime_id=1, specialist_returns=perf)
        
    weights_warmed = router.get_weights(regime_id=1)
    print(f"Warmed Weights (Specialist 5 and 8 should be highest): {weights_warmed}")
    assert weights_warmed[4] > weights_warmed[0], "Specialist 5 weight should increase."
    
    # 3. Test Kelly Cap
    kelly_cap_normal = router.route_kelly_cap(0.2, 0.25)
    kelly_cap_transition = router.route_kelly_cap(0.4, 0.25)
    print(f"Normal Kelly Cap (expected 0.25): {kelly_cap_normal}")
    print(f"Transition Kelly Cap (expected 0.10): {kelly_cap_transition}")
    assert kelly_cap_normal == 0.25, "Kelly should not be capped when transition probability <= 0.35"
    assert kelly_cap_transition == 0.10, "Kelly should be capped to 0.10 when transition probability > 0.35"
    print("✅ All RegimeRouter unit tests passed!")
