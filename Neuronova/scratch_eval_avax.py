import json
import logging
from backtest.backtest_king import run_king_backtest

logging.getLogger().setLevel(logging.ERROR)

sym = "AVAXUSDT"
with open(f"config/optimal_sl_tp_king_meta_{sym}.json", "r") as f:
    cfg = json.load(f)

tp_mult = cfg["tp"]
sl_mult = cfg["sl"]

print("=== FULL CYCLE ===")
stats_full = run_king_backtest(
    symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
    use_dynamic=True, tp_mult=tp_mult, sl_mult=sl_mult
)
for k in ["return_pct", "num_trades", "winrate", "max_drawdown_pct", "sharpe", "sortino", "profit_factor", "calmar", "underwater_pct"]:
    print(f"{k}: {stats_full[k]}")

print("\n=== PRE-2024 ===")
stats_pre = run_king_backtest(
    symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
    use_dynamic=True, tp_mult=tp_mult, sl_mult=sl_mult, end_date="2024-01-01"
)
print(f"Profit Factor: {stats_pre['profit_factor']}")

print("\n=== POST-2024 ===")
stats_post = run_king_backtest(
    symbol=sym, interval="15m", tp=0.015, sl=0.005, conf_min=0.60, model="king_meta",
    use_dynamic=True, tp_mult=tp_mult, sl_mult=sl_mult, start_date="2024-01-01"
)
print(f"Profit Factor: {stats_post['profit_factor']}")
