import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# === Config ===
ROOT = "Neuronova"
TRADE_LOG = os.path.join(ROOT, "logs", "trade_log.csv")
BACKTEST_SUMMARY = os.path.join(ROOT, "reporting", "backtest_summary.csv")
REPORT_DIR = os.path.join(ROOT, "reporting", "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

# === Load Data ===
trades = pd.read_csv(TRADE_LOG, parse_dates=["timestamp"] ) if os.path.exists(TRADE_LOG) else pd.DataFrame()
backtest = pd.read_csv(BACKTEST_SUMMARY) if os.path.exists(BACKTEST_SUMMARY) else pd.DataFrame()

# === Live Trade Statistics ===
def compute_trade_stats(df):
    if df.empty:
        return {}
    df_closed = df[df['status'] == 'CLOSED']
    total_trades = len(df_closed)
    winrate = (df_closed['pnl_pct'] > 0).mean()
    total_return = df_closed['pnl_pct'].sum()
    avg_return = df_closed['pnl_pct'].mean()
    max_dd = 0 if df_closed.empty else (df_closed['pnl_pct'].cumsum().cummax() - df_closed['pnl_pct'].cumsum()).max()
    return {
        'total_trades': total_trades,
        'winrate': winrate,
        'total_return_pct': total_return * 100,
        'avg_return_pct': avg_return * 100,
        'max_drawdown_pct': max_dd * 100
    }

trade_stats = compute_trade_stats(trades)

# === Backtest Summary Metrics ===
# backtest_summary.csv includes multiple models and symbols
# We can pivot or group
backtest_summary = backtest.copy()

# Generate timestamp for report
report_time = datetime.utcnow().strftime("%Y-%m-%d_%H%M%S")

# === Save Summary CSV ===
summary_df = pd.DataFrame([{'metric': k, 'value': v} for k, v in trade_stats.items()])
summary_csv = os.path.join(REPORT_DIR, f"live_trade_stats_{report_time}.csv")
summary_df.to_csv(summary_csv, index=False)

# === Plot Equity Curve ===
if not trades.empty:
    trades['equity'] = (1 + trades['pnl_pct']).cumprod() * 100  # start at 100
    plt.figure(figsize=(10, 5))
    plt.plot(trades['timestamp'], trades['equity'], label='Live Equity')
    plt.title('Live Trade Equity Curve')
    plt.xlabel('Time')
    plt.ylabel('Equity (Base 100)')
    plt.grid()
    equity_png = os.path.join(REPORT_DIR, f"live_equity_curve_{report_time}.png")
    plt.tight_layout()
    plt.savefig(equity_png)
    plt.close()

# === Backtest Plots per Model ===
if not backtest_summary.empty:
    for model in backtest_summary['model'].unique():
        dfm = backtest_summary[backtest_summary['model'] == model]
        plt.figure(figsize=(8, 4))
        plt.bar(dfm['symbol'], dfm['return_pct'])
        plt.title(f'Backtest Return % by Symbol for {model}')
        plt.xlabel('Symbol')
        plt.ylabel('Return %')
        plt.tight_layout()
        png = os.path.join(REPORT_DIR, f"backtest_{model}_returns_{report_time}.png")
        plt.savefig(png)
        plt.close()

# === Generate HTML Report ===
html_parts = [f"<h1>Neuronova Report - {report_time}</h1>"]
if trade_stats:
    html_parts.append("<h2>Live Trade Statistics</h2>")
    html_parts.append(trades.to_html(index=False, classes='table table-striped'))
    html_parts.append(summary_df.to_html(index=False, classes='table table-bordered'))
if not backtest_summary.empty:
    html_parts.append("<h2>Backtest Summary</h2>")
    html_parts.append(backtest_summary.to_html(index=False, classes='table table-striped'))

html_report = "<html><head><title>Neuronova Report</title></head><body>" + "".join(html_parts) + "</body></html>"
html_path = os.path.join(REPORT_DIR, f"report_{report_time}.html")
with open(html_path, 'w') as f:
    f.write(html_report)

print(f"✅ Report generated: {html_path}")
