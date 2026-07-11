import os
import pandas as pd
import numpy as np
from backtest.backtest_classification import simulate_classification_trades as simulate_classification_backtest
from backtest.backtest_tp_sl import simulate_tp_sl
from backtest.backtest_tp_sl_trailing import simulate_trailing_tp_sl

# === CONFIG ===
ROOT = "Neuronova"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
INTERVALS = ["15m"]
PRED_PATH = os.path.join(ROOT, "models/trained/soft_preds")
PRICE_PATH = os.path.join(ROOT, "data")
SUMMARY_SAVE_PATH = os.path.join(ROOT, "reporting/backtest_summary.csv")
os.makedirs(os.path.dirname(SUMMARY_SAVE_PATH), exist_ok=True)

# === LOADERS ===
def load_prices(symbol, interval):
    return pd.read_parquet(os.path.join(PRICE_PATH, symbol, interval, "labeled.parquet"))

def load_class_probs(symbol, interval):
    return pd.read_csv(os.path.join(PRED_PATH, f"{symbol}_{interval}_soft.csv"))

def load_tp_sl_preds(symbol, interval):
    return pd.read_csv(os.path.join(PRED_PATH, f"{symbol}_{interval}_tp_sl_preds.csv"))

# === MAIN RUNNER ===
summary = []

for symbol in SYMBOLS:
    for interval in INTERVALS:
        print(f"\n🧠 Running backtests for {symbol} [{interval}]")

        # === Load common prices
        price_df = load_prices(symbol, interval)

        # === 1. Classification
        try:
            probs = load_class_probs(symbol, interval)
            price_df_cls = price_df.iloc[-len(probs):].reset_index(drop=True)
            res_cls = simulate_classification_backtest(price_df_cls, probs)
            summary.append({
                "symbol": symbol, "interval": interval, "model": "classification",
                "return_pct": res_cls["return_pct"],
                "winrate": res_cls["winrate"],
                "drawdown": res_cls["drawdown"],
                "trades": res_cls["num_trades"]
            })
        except Exception as e:
            print(f"❌ Classification failed for {symbol}: {e}")

        # === 2. TP/SL Fixed
        try:
            preds = load_tp_sl_preds(symbol, interval)
            price_df_tp = price_df.iloc[-len(preds):].reset_index(drop=True)
            res_tp = simulate_tp_sl(price_df_tp, preds)
            summary.append({
                "symbol": symbol, "interval": interval, "model": "tp_sl_fixed",
                "return_pct": res_tp["return_pct"],
                "winrate": res_tp["winrate"],
                "drawdown": res_tp["drawdown"],
                "trades": res_tp["num_trades"]
            })
        except Exception as e:
            print(f"❌ TP/SL fixed failed for {symbol}: {e}")

        # === 3. TP/SL Trailing
        try:
            preds = load_tp_sl_preds(symbol, interval)
            price_df_trail = price_df.iloc[-len(preds):].reset_index(drop=True)
            res_trail = simulate_trailing_tp_sl(price_df_trail, preds)
            summary.append({
                "symbol": symbol, "interval": interval, "model": "tp_sl_trailing",
                "return_pct": res_trail["return_pct"],
                "winrate": res_trail["winrate"],
                "drawdown": res_trail["drawdown"],
                "trades": res_trail["num_trades"]
            })
        except Exception as e:
            print(f"❌ TP/SL trailing failed for {symbol}: {e}")

# === SAVE SUMMARY
df_summary = pd.DataFrame(summary)
df_summary.to_csv(SUMMARY_SAVE_PATH, index=False)
print(f"\n✅ Backtest summary saved: {SUMMARY_SAVE_PATH}")
print(df_summary)
