import numpy as np

class DynamicRiskAdjuster:
    def __init__(
        self,
        base_risk_pct: float = 0.01,
        max_risk_pct: float = 0.05,
        min_risk_pct: float = 0.001,
        max_volatility: float = 0.04,
        min_confidence: float = 0.5,
        kelly_scaling: float = 0.5,
        drawdown_sensitivity: float = 0.5,
        regime_thresholds: tuple = (0.02, 0.04)
    ):
        self.base_risk_pct = base_risk_pct
        self.max_risk_pct = max_risk_pct
        self.min_risk_pct = min_risk_pct
        self.max_volatility = max_volatility
        self.min_confidence = min_confidence
        self.kelly_scaling = kelly_scaling
        self.drawdown_sensitivity = drawdown_sensitivity
        self.regime_thresholds = regime_thresholds

    def volatility_penalty(self, volatility: float) -> float:
        return max(0.3, 1 - (volatility / self.max_volatility))

    def drawdown_penalty(self, drawdown: float) -> float:
        return max(0.2, 1 - drawdown * self.drawdown_sensitivity)

    def confidence_boost(self, confidence: float) -> float:
        if confidence is None:
            return 1.0
        return np.clip((confidence - self.min_confidence) / (1 - self.min_confidence), 0.2, 1.2)

    def kelly_fraction(self, win_rate: float, reward_risk_ratio: float) -> float:
        """
        Kelly Criterion: f = (bp - q) / b
        """
        if reward_risk_ratio <= 0 or win_rate is None or win_rate < 0.01:
            return 0
        loss_rate = 1 - win_rate
        b = reward_risk_ratio
        f = ((b * win_rate) - loss_rate) / b
        return max(0, f * self.kelly_scaling)

    def volatility_regime(self, volatility: float) -> str:
        if volatility < self.regime_thresholds[0]:
            return 'low'
        elif volatility < self.regime_thresholds[1]:
            return 'normal'
        return 'high'

    def adjust(
        self,
        current_volatility: float,
        current_drawdown: float,
        model_confidence: float = None,
        win_rate: float = None,
        reward_risk_ratio: float = None,
        verbose: bool = False
    ) -> float:
        """
        Core logic to compute dynamic position risk allocation.
        Returns a value in [min_risk_pct, max_risk_pct].
        """
        vol_penalty = self.volatility_penalty(current_volatility)
        dd_penalty = self.drawdown_penalty(current_drawdown)
        conf_boost = self.confidence_boost(model_confidence)
        kelly_risk = self.kelly_fraction(win_rate, reward_risk_ratio)
        regime = self.volatility_regime(current_volatility)

        if regime == 'low':
            base = self.base_risk_pct * 1.4
        elif regime == 'normal':
            base = self.base_risk_pct
        else:
            base = self.base_risk_pct * 0.6  # conservative in high volatility

        adjusted_risk = base * vol_penalty * dd_penalty * conf_boost

        if kelly_risk > 0:
            adjusted_risk = (adjusted_risk + kelly_risk) / 2

        final_risk = float(np.clip(adjusted_risk, self.min_risk_pct, self.max_risk_pct))

        if verbose:
            print(f"🔍 Regime: {regime}, Vol Penalty: {vol_penalty:.3f}, "
                  f"DD Penalty: {dd_penalty:.3f}, Conf Boost: {conf_boost:.3f}, "
                  f"Kelly: {kelly_risk:.4f} → Final Risk: {final_risk:.4f}")

        return final_risk
