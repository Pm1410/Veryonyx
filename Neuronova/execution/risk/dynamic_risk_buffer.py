from risk.dynamic_risk_buffer import DynamicRiskBuffer
from datetime import datetime, timedelta
import pandas as pd

# === Simulated Equity Curve (7 steps)
equity = pd.Series([100000, 102000, 99000, 97000, 96000, 95500, 96000])
times = pd.date_range(end=datetime.utcnow(), periods=len(equity), freq="H")
equity_curve = pd.Series(data=equity.values, index=times)

# === Simulated current market context
current_volatility = 0.045  # e.g., 4.5% recent vol
current_time = datetime.utcnow()

# === Initialize buffer
risk_buffer = DynamicRiskBuffer(
    trailing_window=72,              # Use trailing 72 hours by default
    drawdown_threshold=0.07,         # Max 7% DD allowed
    vol_threshold=0.05,              # Trigger caution if vol > 5%
    chop_penalty=True,              # Reduce risk if regime = 'chop'
)

# === Update buffer status
status = risk_buffer.update(
    equity_curve=equity_curve,
    current_volatility=current_volatility,
    current_time=current_time,
    market_regime="chop"             # trend / chop / unknown
)

# === Interpret signal
print("🛡️ Dynamic Risk Buffer Status:", status["status"])
print("📉 Cumulative Drawdown:", status['drawdown_pct'])
print("⚡ Volatility:", current_volatility)
print("🧠 Regime:", status.get("market_regime", "N/A"))
