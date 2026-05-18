import os
import pandas as pd
import matplotlib.pyplot as plt

# === Config ===
ROOT = "Neuronova"
TRADE_LOG = os.path.join(ROOT, "logs", "trade_log.csv")
EQUITY_CSV = os.path.join(ROOT, "logs", "equity_curve.csv")
PLOT_PATH = os.path.join(ROOT, "reporting", "reports", "equity_curve_live.png")

# === Load Trades ===
def load_trades():
    if not os.path.exists(TRADE_LOG):
        print("⚠️ No trade log found.")
        return pd.DataFrame()
    df = pd.read_csv(TRADE_LOG, parse_dates=["timestamp"] )
    return df[df['status'] == 'CLOSED'].copy()

# === Compute Equity Curve ===
def compute_equity_curve(trades_df):
    if trades_df.empty:
        return pd.DataFrame()
    # Starting equity at 100
    trades_df = trades_df.sort_values('timestamp')
    trades_df['pnl_return'] = trades_df['pnl_pct']
    trades_df['equity'] = (1 + trades_df['pnl_return']).cumprod() * 100
    return trades_df[['timestamp', 'equity']]

# === Save Equity CSV ===
def save_equity_csv(equity_df):
    os.makedirs(os.path.dirname(EQUITY_CSV), exist_ok=True)
    equity_df.to_csv(EQUITY_CSV, index=False)
    print(f"✅ Equity curve saved to {EQUITY_CSV}")

# === Plot Equity Curve ===
def plot_equity(equity_df):
    if equity_df.empty:
        print("⚠️ No equity data to plot.")
        return
    plt.figure(figsize=(10,5))
    plt.plot(equity_df['timestamp'], equity_df['equity'], label='Live Equity')
    plt.title('Real-time Equity Curve')
    plt.xlabel('Time')
    plt.ylabel('Equity (Base 100)')
    plt.grid(True)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()
    print(f"✅ Equity curve plot saved to {PLOT_PATH}")

# === Main ===
if __name__ == '__main__':
    df_closed = load_trades()
    equity_df = compute_equity_curve(df_closed)
    if not equity_df.empty:
        save_equity_csv(equity_df)
        plot_equity(equity_df)
    else:
        print("⚠️ No closed trades to compute equity.")
