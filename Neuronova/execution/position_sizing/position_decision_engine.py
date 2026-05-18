import numpy as np
import pandas as pd
from position_sizing.hybrid_sizing import get_hybrid_position_size
from risk.risk_manager import is_trade_allowed
from regime_shift.regime_aware_routing import inference_router
from datetime import datetime

def position_decision_engine(probabilities: np.ndarray,
                              latest_df: pd.DataFrame,
                              tp: float,
                              sl: float,
                              close_prices: pd.Series,
                              current_price: float,
                              current_pnl_pct: float) -> dict:
    """
    Final signal fusion layer that:
    - Computes position size
    - Routes based on regime
    - Applies risk gates

    Returns:
        dict {
            allowed: bool,
            final_signal: float,
            position_size: float,
            tp_value: float,
            sl_value: float,
            regime_info: dict
        }
    """
    # === Route via regime
    ml_pred = probabilities[1]  # example: class 1 = "buy"
    rl_pred = probabilities[1] + 0.05  # sample adjusted RL prob
    regime_info = inference_router(latest_df, ml_pred, rl_pred)

    # === Scale TP/SL with buffer
    tp_buffer = regime_info["tp_buffer"]
    sl_buffer = regime_info["sl_buffer"]
    tp_value = current_price * (1 + tp_buffer / 100)
    sl_value = current_price * (1 - sl_buffer / 100)

    # === Calculate hybrid position size
    base_position_size = get_hybrid_position_size(
        confidence=np.max(probabilities),
        tp=tp,
        sl=sl,
        close_prices=close_prices,
        method="percent"
    )

    # === Apply regime-specific scale
    position_size = base_position_size * regime_info["position_scale"]
    position_size = round(float(np.clip(position_size, 0.01, 1.0)), 4)

    # === Risk Manager
    allowed = is_trade_allowed("AUTO", position_size, current_pnl_pct)

    return {
        "allowed": allowed,
        "final_signal": regime_info["final_signal"],
        "position_size": position_size,
        "tp_value": tp_value,
        "sl_value": sl_value,
        "regime_id": regime_info["regime_id"],
        "strategy": regime_info["strategy"],
        "timestamp": datetime.utcnow().isoformat()
    }


# === Sample Run ===
if __name__ == "__main__":
    dummy_probs = np.array([0.2, 0.6, 0.2])
    dummy_df = pd.DataFrame({"regime": [1]})
    close_series = pd.Series(np.random.normal(100, 1, 50))
    result = position_decision_engine(
        probabilities=dummy_probs,
        latest_df=dummy_df,
        tp=1.2,
        sl=0.6,
        close_prices=close_series,
        current_price=100.0,
        current_pnl_pct=-0.01
    )
    print("🧠 Position Decision Output:\n", result)
