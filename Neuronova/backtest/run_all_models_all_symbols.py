import os
import sys
import glob
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from backtest.backtest_king import run_king_backtest

# Identify all symbols
processed_dir = "data/processed"
symbols = sorted([d for d in os.listdir(processed_dir) if os.path.isdir(os.path.join(processed_dir, d))])

all_results = []
interval = "15m"

# Baseline params
TP = 0.015
SL = 0.005
CONF_MIN = 0.50  # Lowered slightly to ensure most submodels trigger trades

# Create report directory
os.makedirs("reporting", exist_ok=True)

for symbol in symbols:
    preds_dir = os.path.join(processed_dir, symbol, interval, "soft_preds")
    if not os.path.exists(preds_dir):
        print(f"Skipping {symbol}, no soft_preds directory.")
        continue
    
    parquet_files = glob.glob(os.path.join(preds_dir, "*.parquet"))
    
    # Sort files to run meta models first or just alphabetically
    parquet_files = sorted(parquet_files)
    
    for pfile in parquet_files:
        basename = os.path.basename(pfile)
        
        # Determine the model key expected by backtest_king
        if basename.endswith("_oof.parquet"):
            model_key = basename.replace("_oof.parquet", "")
        elif basename.endswith(".parquet"):
            model_key = basename.replace(".parquet", "")
        else:
            continue
            
        print(f"\n=======================================================")
        print(f"Running backtest for {symbol} - {model_key}")
        print(f"=======================================================")
        
        try:
            curr_conf = CONF_MIN
            if "catboost" in model_key or "lgbm" in model_key or "xgb" in model_key:
                curr_conf = 0.45
            
            stats = run_king_backtest(
                symbol=symbol,
                interval=interval,
                tp=TP,
                sl=SL,
                conf_min=curr_conf,
                model=model_key,
                use_dynamic=False,
                start_date=None, 
                end_date=None
            )
            
            result = {
                "Symbol": symbol,
                "Model": model_key,
                "Trades": stats.get("num_trades", 0),
                "WinRate (%)": stats.get("winrate", 0),
                "Return (%)": stats.get("return_pct", 0),
                "Max DD (%)": stats.get("max_drawdown_pct", 0),
                "Sharpe": stats.get("sharpe", 0),
                "Sortino": stats.get("sortino", 0),
                "Profit Factor": stats.get("profit_factor", 0),
                "Calmar": stats.get("calmar", 0)
            }
            all_results.append(result)
        except Exception as e:
            print(f"❌ Failed {symbol} {model_key}: {e}")

df = pd.DataFrame(all_results)
df.to_csv("reporting/all_models_all_symbols_report.csv", index=False)
print("\n✅ All backtests completed. Results saved to reporting/all_models_all_symbols_report.csv")
