import sys
import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from backtest.backtest_king import load_predictions, load_prices, simulate, run_king_backtest

SYMBOLS = ["AVAXUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "SOLUSDT"]
INTERVAL = "15m"
CONF_MIN_OPTIONS = [0.50, 0.55, 0.60]
TP_MULT_OPTIONS = [1.0, 1.5, 2.0, 2.5]
SL_MULT_OPTIONS = [1.5, 2.0, 2.5, 3.0]
MODEL = "king_meta"

best_configs = {}

for symbol in SYMBOLS:
    print(f"\n🚀 Sweeping {symbol}...")
    try:
        pred_df = load_predictions(symbol, INTERVAL, MODEL)
        price_df = load_prices(symbol, INTERVAL)
    except Exception as e:
        print(f"Failed to load data for {symbol}: {e}")
        continue

    metrics_path = f"data/{symbol}/metrics/metrics.parquet"
    if os.path.exists(metrics_path):
        metrics_df = pd.read_parquet(metrics_path)
        if "timestamp" in metrics_df.columns:
            metrics_df = metrics_df.set_index("timestamp")
        metrics_df.index = pd.to_datetime(metrics_df.index)
        price_df["vol_percentile_30h"] = price_df["volume"].rolling(120).rank(pct=True)
        price_df = price_df.join(metrics_df[["sum_open_interest"]], how="left").ffill()
        oi = price_df["sum_open_interest"]
        price_df["oi_delta_percentile_30h"] = oi.pct_change().rolling(120).rank(pct=True)
        price_df = price_df.drop(columns=["sum_open_interest"])
    else:
        price_df["vol_percentile_30h"] = 1.0
        price_df["oi_delta_percentile_30h"] = 0.0

    best_score = -9999
    best_conf = None

    for conf in CONF_MIN_OPTIONS:
        for tp in TP_MULT_OPTIONS:
            for sl in SL_MULT_OPTIONS:
                try:
                    stats = simulate(price_df, pred_df, conf_min=conf, use_dynamic=True, tp_mult=tp, sl_mult=sl, symbol=symbol)
                    # Use return * sharpe as the optimization metric to find safe but profitable configs
                    score = stats["return_pct"] * max(stats["sharpe"], 0.1) 
                    
                    if score > best_score:
                        best_score = score
                        best_conf = {
                            "tp_mult": tp, 
                            "sl_mult": sl, 
                            "conf_min": conf, 
                            "return_pct": stats["return_pct"], 
                            "sharpe": stats["sharpe"],
                            "trades": stats["num_trades"]
                        }
                except:
                    pass

    if best_conf is None or best_conf["trades"] == 0:
        print(f"⚠️ No profitable trades found for {symbol}. Using fallback.")
        best_conf = {"tp_mult": 1.5, "sl_mult": 2.0, "conf_min": 0.50, "return_pct": 0, "sharpe": 0, "trades": 0}

    print(f"✅ Best Config for {symbol}: {best_conf}")
    best_configs[symbol] = best_conf

    # Execute the actual backtest script to generate the trade logs
    run_king_backtest(
        symbol=symbol, interval=INTERVAL, tp=0.015, sl=0.005,
        conf_min=best_conf["conf_min"], model=MODEL, use_dynamic=True,
        tp_mult=best_conf["tp_mult"], sl_mult=best_conf["sl_mult"]
    )

# Write configs to a report log so we can inject them into the markdown
import json
with open("reporting/optimal_configs.json", "w") as f:
    json.dump(best_configs, f, indent=4)
