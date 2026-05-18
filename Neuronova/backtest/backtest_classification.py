import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# os.chdir(r"C:\Users\Prateek Mukherjee\Veyronyx")

# ========== Config ==========
ROOT = "Neuronova"
PRED_PATH = os.path.join(ROOT, "prediction")
PRICE_PATH = os.path.join(ROOT, "data")
SAVE_PNL_PATH = os.path.join(ROOT, "reporting/pnl_classification.csv")
os.makedirs(os.path.dirname(SAVE_PNL_PATH), exist_ok=True)

# === Hyperparameters ===
ENTRY_DELAY = 1
HOLD_PERIOD = 10
FEE = 0.001
MIN_PROFIT = 0.002

# ========== Loaders ==========
def load_predictions(symbol, interval="15m"):
    pred_file = os.path.join(PRED_PATH, f"{symbol}_{interval}", "dreamer.csv")
    if not os.path.exists(pred_file):
        raise FileNotFoundError(f"❌ Prediction file not found: {pred_file}")
    df = pd.read_csv(pred_file, parse_dates=["timestamp"]).set_index("timestamp")
    return df, os.path.splitext(os.path.basename(pred_file))[0]

def load_prices(symbol, interval="15m"):
    price_file = os.path.join(PRICE_PATH, symbol, interval, "labeled.parquet")
    if not os.path.exists(price_file):
        raise FileNotFoundError(f"❌ Price file not found: {price_file}")
    df = pd.read_parquet(price_file)
    df = df.set_index("timestamp")
    return df

# ========== Simulator ==========
def simulate_classification_trades(price_df, soft_df, threshold=0.45):
    soft_df = soft_df.copy()
    soft_df.columns = [col.lower() for col in soft_df.columns]

    # Auto-detect prob columns
    if "class_0" in soft_df.columns:
        long_col, short_col = "class_0", "class_2"
    elif "prob_up" in soft_df.columns:
        long_col, short_col = "prob_up", "prob_down"
    else:
        raise ValueError("❌ Soft predictions must include class_0/class_2 or prob_up/prob_down")

    soft_df = soft_df[[long_col, short_col]].rename(columns={long_col: "long_prob", short_col: "short_prob"})

    joined = price_df.join(soft_df, how="inner").dropna()
    balance = 1000
    balance_curve, signals, trades = [], [], []

    for i in range(len(joined) - HOLD_PERIOD - ENTRY_DELAY):
        row = joined.iloc[i]
        price_entry = joined.iloc[i + ENTRY_DELAY]["close"]
        price_exit = joined.iloc[i + ENTRY_DELAY + HOLD_PERIOD]["close"]

        if row["long_prob"] > threshold:
            pnl = (price_exit - price_entry) / price_entry - FEE
            balance *= (1 + pnl)
            trades.append(pnl)
            signals.append("long")
        elif row["short_prob"] > threshold:
            pnl = (price_entry - price_exit) / price_entry - FEE
            balance *= (1 + pnl)
            trades.append(pnl)
            signals.append("short")
        else:
            trades.append(0)
            signals.append("hold")

        balance_curve.append(balance)

    trades_nonzero = [t for t in trades if t != 0]
    winrate = np.mean([1 if t > MIN_PROFIT else 0 for t in trades_nonzero]) if trades_nonzero else 0.0
    num_trades = len(trades_nonzero)

    return {
        "balance_curve": balance_curve,
        "trades": trades,
        "signals": signals,
        "final_balance": balance,
        "return_pct": (balance - 1000) / 1000 * 100,
        "winrate": winrate,
        "num_trades": num_trades,
        "drawdown": max_drawdown(balance_curve),
        "signal_counts": pd.Series(signals).value_counts()
    }

# ========== Metrics ==========
def max_drawdown(curve):
    peak = -np.inf
    drawdowns = []
    for value in curve:
        if value > peak:
            peak = value
        dd = (peak - value) / peak
        drawdowns.append(dd)
    return max(drawdowns) if drawdowns else 0.0

# ========== Main ==========
if __name__ == "__main__":
    symbol = "SOLUSDT"
    interval = "15m"

    soft_df, model_name = load_predictions(symbol, interval)
    price_df = load_prices(symbol, interval)

    result = simulate_classification_trades(price_df, soft_df)

    print("\n📊 Classification Backtest Summary")
    print(f"Model: {model_name} | Symbol: {symbol} | Interval: {interval}")
    print(f"Final Balance: ${result['final_balance']:.2f}")
    print(f"Total Return: {result['return_pct']:.2f}%")
    print(f"Winrate: {result['winrate']*100:.2f}%")
    print(f"Trades Executed: {result['num_trades']}")
    print(f"Max Drawdown: {result['drawdown']*100:.2f}%")
    print(f"Signal Distribution:\n{result['signal_counts'].to_string()}")

    # Save PnL
    pd.DataFrame({
        "balance": result["balance_curve"],
        "signal": result["signals"],
        "pnl": result["trades"]
    }).to_csv(SAVE_PNL_PATH, index=False)
    print(f"✅ PnL saved to {SAVE_PNL_PATH}")

    # Plot
    plt.figure(figsize=(10, 4))
    plt.plot(result["balance_curve"], label="Equity Curve", linewidth=2)
    plt.title(f"{model_name.upper()} Backtest | {symbol} {interval}")
    plt.xlabel("Trade Index")
    plt.ylabel("Balance")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
