import json
import logging
from backtest.backtest_king import run_king_backtest
import pandas as pd

logging.getLogger().setLevel(logging.ERROR)

symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "AVAXUSDT"]
results = []

for sym in symbols:
    print(f"Evaluating {sym}...")
    with open(f"config/optimal_sl_tp_king_meta_{sym}.json", "r") as f:
        cfg = json.load(f)
        
    use_dyn = cfg.get("use_dynamic", True)
    tp_mult = cfg["tp"]
    sl_mult = cfg["sl"]
    
    # 1. Full cycle
    stats_full = run_king_backtest(
        symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
        use_dynamic=use_dyn, tp_mult=tp_mult, sl_mult=sl_mult
    )
    
    # 2. Pre-2024
    stats_pre = run_king_backtest(
        symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
        use_dynamic=use_dyn, tp_mult=tp_mult, sl_mult=sl_mult, end_date="2024-01-01"
    )
    
    # 3. Post-2024
    stats_post = run_king_backtest(
        symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
        use_dynamic=use_dyn, tp_mult=tp_mult, sl_mult=sl_mult, start_date="2024-01-01"
    )
    
    pf_full = stats_full["profit_factor"]
    pf_pre = stats_pre["profit_factor"]
    pf_post = stats_post["profit_factor"]
    dd_full = stats_full["max_drawdown_pct"]
    
    ratio = pf_post / pf_pre if pf_pre > 0 else float('inf')
    
    results.append({
        "Symbol": sym,
        "TPx": tp_mult,
        "SLx": sl_mult,
        "Full PF": round(pf_full, 2),
        "Pre-24 PF": round(pf_pre, 2),
        "Post-24 PF": round(pf_post, 2),
        "Post/Pre Ratio": round(ratio, 2),
        "Max DD %": round(dd_full, 2),
    })

df = pd.DataFrame(results)
print("\n" + "="*80)
print("DEPLOMENT CHECKLIST COMPARISON")
print("="*80)
print(df.to_markdown(index=False))
print("="*80)
