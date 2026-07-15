import os
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)

symbols = ["AVAXUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "SOLUSDT"]

os.makedirs("reporting", exist_ok=True)

def run_wf_backtest(sym):
    print(f"Starting WF Backtest for {sym}...")
    cmd = [
        "python3", "-c", 
        f"import sys; sys.path.insert(0, '{PROJECT_ROOT}'); "
        f"from backtest.walk_forward_backtest import run_walk_forward_backtest; df = run_walk_forward_backtest('{sym}', '15m'); "
        f"if df is not None: df.to_csv('reporting/wf_test_{sym}.csv')"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    summary_lines = [line for line in res.stderr.split('\n') if 'Walk-Forward Summary' in line or 'Profitable' in line or 'Median' in line or 'Average PnL' in line or 'Below target' in line or 'Median Profit Factor' in line]
    return sym, "\n".join(summary_lines), res.stderr

print("1. Running sweep_king.py --walk-forward...")
cmd_sweep = [
    "python3", "backtest/sweep_king.py",
    "--symbols"
] + symbols + [
    "--model", "king_meta",
    "--walk-forward",
    "--sl-list", "1.0", "1.5", "2.0", "3.0",
    "--tp-list", "1.0", "1.5", "2.0"
]
# Redirect output to file so it doesn't flood and user can see it
with open("reporting/sweep_king_wf.log", "w") as f:
    subprocess.run(cmd_sweep, stdout=f, stderr=subprocess.STDOUT)

print("2. Running walk_forward_backtest.py (Sequential to avoid GPU OOM)...")
results = {}
for sym in symbols:
    sym_name, summary, full_log = run_wf_backtest(sym)
    results[sym_name] = summary
    with open(f"reporting/wf_full_log_{sym_name}.txt", "w") as f:
        f.write(full_log)
    print(f"Finished {sym_name}")

with open("reporting/walk_forward_summary.txt", "w") as f:
    f.write("=== walk_forward_backtest.py Results ===\n\n")
    for sym in symbols:
        f.write(f"--- {sym} ---\n")
        f.write(results.get(sym, "No result"))
        f.write("\n\n")

print("✅ All Walk-Forward backtests done. Reports saved in reporting/")
