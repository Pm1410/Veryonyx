import os
import pandas as pd
import numpy as np
from glob import glob
from tqdm import tqdm
# os.chdir(r"C:\Users\Prateek Mukherjee\Veyronyx")

# === Config ===
ROOT = "Neuronova"
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
REPORT_PATH = os.path.join(ROOT, "reporting", "soft_model_backtests.csv")
START_BALANCE = 1000
TP = 0.01   # Take Profit +1%
SL = -0.005 # Stop Loss -0.5%

def simulate_trade(prices, signal):
    for i in range(1, len(prices)):
        move = (prices[i] - prices[0]) / prices[0]
        if signal == 2:  # Long
            if move >= TP: return TP
            if move <= SL: return SL
        elif signal == 0:  # Short
            if move <= -TP: return TP
            if move >= -SL: return SL
    return 0  # Hold or no hit

def backtest_model(df):
    df = df.sort_values("timestamp")
    df["signal"] = df[["prob_down", "prob_neutral", "prob_up"]].idxmax(axis=1).map({
        "prob_down": 0,
        "prob_neutral": 1,
        "prob_up": 2
    })

    balance = START_BALANCE
    max_balance = balance
    drawdown = 0
    wins, losses, trades = 0, 0, 0
    signals = df["signal"].values
    prices = df["price"].values

    for i in range(len(df) - 10):
        signal = signals[i]
        if signal == 1:
            continue
        prices_slice = prices[i:i+10]
        if len(prices_slice) < 2:
            continue
        ret = simulate_trade(prices_slice, signal)
        balance *= (1 + ret)
        trades += 1
        if ret > 0:
            wins += 1
        else:
            losses += 1
        max_balance = max(max_balance, balance)
        drawdown = max(drawdown, (max_balance - balance) / max_balance)

    return {
        "final_balance": round(balance, 2),
        "total_return_pct": round(100 * (balance - START_BALANCE) / START_BALANCE, 2),
        "winrate": round(100 * wins / max(trades, 1), 2),
        "max_drawdown_pct": round(100 * drawdown, 2),
        "trades": trades,
        "signal_hold": int((signals == 1).sum()),
        "signal_short": int((signals == 0).sum()),
        "signal_long": int((signals == 2).sum())
    }

def main():
    all_results = []
    symbols = os.listdir(PROCESSED_DIR)

    for symbol in tqdm(symbols, desc="🔍 Symbols"):
        symbol_dir = os.path.join(PROCESSED_DIR, symbol)
        if not os.path.isdir(symbol_dir): continue

        for interval in os.listdir(symbol_dir):
            interval_dir = os.path.join(symbol_dir, interval)
            soft_dir = os.path.join(interval_dir, "soft_preds")
            label_path = os.path.join(ROOT, "data", symbol, interval, "labeled.parquet")

            if not os.path.exists(soft_dir) or not os.path.exists(label_path):
                continue

            try:
                price_df = pd.read_parquet(label_path)
                price_df = price_df.set_index("timestamp")[["close"]].rename(columns={"close": "price"})
            except:
                continue

            for model_file in os.listdir(soft_dir):
                if not model_file.endswith(".csv"): continue
                model_name = model_file.replace(".csv", "")
                soft_path = os.path.join(soft_dir, model_file)

                try:
                    soft_df = pd.read_csv(soft_path, parse_dates=["timestamp"]).set_index("timestamp")
                    merged = soft_df.join(price_df, how="inner").dropna()
                    if len(merged) < 500:
                        continue

                    metrics = backtest_model(merged.reset_index())
                    metrics.update({
                        "model": model_name,
                        "symbol": symbol,
                        "interval": interval
                    })
                    all_results.append(metrics)

                except Exception as e:
                    print(f"❌ Error with {symbol}-{interval}-{model_name}: {e}")
                    continue

    # === Save CSV
    result_df = pd.DataFrame(all_results)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    result_df.to_csv(REPORT_PATH, index=False)
    print(f"\n✅ Saved soft model backtest summary to {REPORT_PATH}")

if __name__ == "__main__":
    main()
