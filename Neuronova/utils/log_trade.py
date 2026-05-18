import os
import pandas as pd
from datetime import datetime

LOG_PATH = "Neuronova/logs/trade_log.csv"

def log_trade_entry(symbol, interval, direction, position_size, tp, sl, entry_price=None):
    """
    Appends a new OPEN trade to the trade log.
    """
    log_exists = os.path.exists(LOG_PATH)

    new_trade = {
        "timestamp": datetime.utcnow(),
        "symbol": symbol,
        "interval": interval,
        "direction": direction,
        "position_size": round(position_size, 3),
        "tp": round(tp, 3),
        "sl": round(sl, 3),
        "entry_price": entry_price if entry_price is not None else 0.0,
        "exit_price": 0.0,
        "pnl_pct": 0.0,
        "status": "OPEN"
    }

    df = pd.DataFrame([new_trade])
    if log_exists:
        df.to_csv(LOG_PATH, mode='a', index=False, header=False)
    else:
        df.to_csv(LOG_PATH, mode='w', index=False, header=True)

    print("📝 Trade logged:", new_trade)
