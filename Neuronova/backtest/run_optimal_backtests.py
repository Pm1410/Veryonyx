import os
import sys
import json
import pandas as pd
from tabulate import tabulate

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from backtest.backtest_king import run_king_backtest

symbols = ["AVAXUSDT", "BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT"]
model = "king_meta"

results = []

print("🚀 Re-Backtesting all symbols using optimal sweep configurations...\n")

for symbol in symbols:
    config_path = f"config/optimal_sl_tp_{model}_{symbol}.json"
    
    if not os.path.exists(config_path):
        print(f"⚠️ Missing optimal config for {symbol}, skipping...")
        continue
        
    with open(config_path, "r") as f:
        config = json.load(f)
        
    tp = config["tp"]
    sl = config["sl"]
    
    print(f"--- Re-testing {symbol} with Optimal TP={tp*100:.2f}% | SL={sl*100:.2f}% ---")
    
    stats = run_king_backtest(
        symbol=symbol,
        interval="15m",
        tp=tp,
        sl=sl,
        conf_min=0.55,  # Baseline conf
        model=model,
        use_dynamic=False
    )
    
    results.append({
        "Symbol": symbol,
        "TP (%)": tp * 100,
        "SL (%)": sl * 100,
        "Return (%)": stats["return_pct"],
        "Win Rate (%)": stats["winrate"],
        "Max DD (%)": stats["max_drawdown_pct"],
        "Sharpe": stats["sharpe"],
        "Sortino": stats["sortino"],
        "Trades": stats["num_trades"]
    })

df = pd.DataFrame(results)

md = "# 👑 Optimal Configuration Backtest Report\n\n"
md += "> **Overview**: Backtest results using the optimal static configurations found by the `sweep_king` parameter grid search across all assets.\n\n"
md += df.to_markdown(index=False)

report_path = "reporting/optimal_rebacktest_report.md"
with open(report_path, "w") as f:
    f.write(md)

print("\n✅ Re-backtest complete! Report saved to", report_path)
print("\n" + df.to_markdown(index=False))
