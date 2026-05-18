import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === Config ===
ROOT = "Neuronova"
PRED_PATH = os.path.join(ROOT, "data/soft_preds")
PRICE_PATH = os.path.join(ROOT, "data/processed")
os.makedirs(os.path.join(ROOT, "reporting"), exist_ok=True)

FEE = 0.001
MAX_HOLD = 20
MIN_PROFIT = 0.002
FIXED_TP = 0.02    # 2%
FIXED_SL = 0.01    # 1%

# === Loaders ===
def load_preds(symbol, interval):
    return pd.read_csv(os.path.join(PRED_PATH, f"{symbol}_{interval}_tp_sl_preds.csv"))

def load_prices(symbol, interval):
    return pd.read_parquet(os.path.join(ROOT, "data", symbol, interval, "labeled.parquet"))

# === Core Backtest Logic (shared)
def run_backtest(price_df, tp_list, sl_list, label="model"):
    balance = 1000
    equity, trades, hits = [], [], []

    for i in range(len(tp_list) - MAX_HOLD):
        entry = price_df.iloc[i]["close"]
        tp = tp_list[i]
        sl = sl_list[i]
        tp_price = entry * (1 + tp)
        sl_price = entry * (1 - sl)

        exit_price = price_df.iloc[i + MAX_HOLD]["close"]
        hit = "timeout"

        for j in range(1, MAX_HOLD + 1):
            high = price_df.iloc[i + j]["high"]
            low = price_df.iloc[i + j]["low"]

            if low <= sl_price:
                exit_price = sl_price
                hit = "SL"
                break
            elif high >= tp_price:
                exit_price = tp_price
                hit = "TP"
                break

        pnl = (exit_price - entry) / entry - FEE
        balance *= (1 + pnl)
        trades.append(pnl)
        equity.append(balance)
        hits.append(hit)

    return {
        "equity": equity,
        "trades": trades,
        "hits": hits,
        "return_pct": (balance - 1000) / 1000 * 100,
        "final_balance": balance,
        "winrate": np.mean([1 if t > MIN_PROFIT else 0 for t in trades]),
        "num_trades": len(trades)
    }

# === Run
if __name__ == "__main__":
    symbol = "BTCUSDT"
    interval = "15m"

    preds = load_preds(symbol, interval)
    prices = load_prices(symbol, interval)
    prices = prices.iloc[-len(preds):].reset_index(drop=True)

    tp_model = preds["tp"]
    sl_model = preds["sl"]
    tp_fixed = [FIXED_TP] * len(preds)
    sl_fixed = [FIXED_SL] * len(preds)

    result_model = run_backtest(prices, tp_model, sl_model, "model")
    result_fixed = run_backtest(prices, tp_fixed, sl_fixed, "fixed")

    print("\n📊 TP/SL Model vs Fixed Strategy")
    print(f"Model → Return: {result_model['return_pct']:.2f}%, Winrate: {result_model['winrate']*100:.2f}%")
    print(f"Fixed → Return: {result_fixed['return_pct']:.2f}%, Winrate: {result_fixed['winrate']*100:.2f}%")

    # Plot
    plt.plot(result_model["equity"], label="TP/SL Model")
    plt.plot(result_fixed["equity"], label="Fixed TP=2%, SL=1%")
    plt.title(f"Compare: Neuronova TP/SL vs Fixed | {symbol} {interval}")
    plt.xlabel("Trades")
    plt.ylabel("Balance")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
