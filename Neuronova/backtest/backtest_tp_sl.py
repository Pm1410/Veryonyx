import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === CONFIG ===
ROOT = "Neuronova"
PRED_PATH = os.path.join(ROOT, "data/soft_preds")
PRICE_PATH = os.path.join(ROOT, "data/processed")
SAVE_PNL_PATH = os.path.join(ROOT, "reporting/pnl_tp_sl_trailing.csv")
os.makedirs(os.path.dirname(SAVE_PNL_PATH), exist_ok=True)

FEE = 0.001
MAX_HOLD_BARS = 20
TRAIL_STEP = 1     # Update SL/TP every n bars
MIN_PROFIT = 0.002

# === LOADERS ===
def load_tp_sl_preds(symbol, interval="15m"):
    return pd.read_csv(os.path.join(PRED_PATH, f"{symbol}_{interval}_tp_sl_preds.csv"))

def load_price_data(symbol, interval="15m"):
    return pd.read_parquet(os.path.join(ROOT, "data", symbol, interval, "labeled.parquet"))

# === DRAWDOWN ===
def max_drawdown(equity):
    peak, dd = -np.inf, []
    for val in equity:
        if val > peak:
            peak = val
        dd.append((peak - val) / peak)
    return max(dd)

# === TRAILING BACKTEST ===
def simulate_trailing_tp_sl(price_df, pred_df):
    balance = 1000
    equity_curve, trades, signals = [], [], []

    for i in range(len(pred_df) - MAX_HOLD_BARS):
        entry_price = price_df.iloc[i]["close"]
        tp_pct = pred_df.iloc[i]["tp"]
        sl_pct = pred_df.iloc[i]["sl"]

        tp_price = entry_price * (1 + tp_pct)
        sl_price = entry_price * (1 - sl_pct)
        max_price = entry_price
        min_price = entry_price

        hit = "timeout"
        exit_price = price_df.iloc[i + MAX_HOLD_BARS]["close"]

        for j in range(1, MAX_HOLD_BARS + 1):
            row = price_df.iloc[i + j]
            high, low, close = row["high"], row["low"], row["close"]

            # Trailing logic update every TRAIL_STEP bars
            if j % TRAIL_STEP == 0:
                max_price = max(max_price, high)
                min_price = min(min_price, low)
                tp_price = max(tp_price, max_price * 0.999)  # trail TP up
                sl_price = max(sl_price, max_price * 0.995)  # trail SL up (for long)

            # Check SL first
            if low <= sl_price:
                exit_price = sl_price
                hit = "SL"
                break
            elif high >= tp_price:
                exit_price = tp_price
                hit = "TP"
                break

        pnl = (exit_price - entry_price) / entry_price - FEE
        balance *= (1 + pnl)

        trades.append(pnl)
        equity_curve.append(balance)
        signals.append(hit)

    return {
        "balance_curve": equity_curve,
        "trades": trades,
        "signals": signals,
        "final_balance": balance,
        "return_pct": (balance - 1000) / 1000 * 100,
        "winrate": np.mean([1 if t > MIN_PROFIT else 0 for t in trades]),
        "num_trades": len(trades),
        "drawdown": max_drawdown(equity_curve)
    }

# === RUN BACKTEST ===
if __name__ == "__main__":
    symbol = "BTCUSDT"
    interval = "15m"

    preds = load_tp_sl_preds(symbol, interval)
    prices = load_price_data(symbol, interval)
    prices = prices.iloc[-len(preds):].reset_index(drop=True)

    result = simulate_trailing_tp_sl(prices, preds)

    print("\n📊 Trailing TP/SL Backtest Summary")
    print(f"Final Balance: ${result['final_balance']:.2f}")
    print(f"Total Return: {result['return_pct']:.2f}%")
    print(f"Winrate: {result['winrate']*100:.2f}%")
    print(f"Trades Executed: {result['num_trades']}")
    print(f"Max Drawdown: {result['drawdown']*100:.2f}%")

    pd.DataFrame({
        "balance": result["balance_curve"],
        "signal": result["signals"],
        "pnl": result["trades"]
    }).to_csv(SAVE_PNL_PATH, index=False)
    print(f"\n✅ Trailing PnL saved to {SAVE_PNL_PATH}")

    plt.plot(result["balance_curve"], label="Equity (Trailing)")
    plt.title(f"TP/SL Trailing Backtest: {symbol} | {interval}")
    plt.xlabel("Trades")
    plt.ylabel("Balance")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()
