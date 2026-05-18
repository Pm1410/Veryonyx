import os
import pandas as pd
import matplotlib.pyplot as plt

# === Config ===
ROOT = "Neuronova"
EQUITY_CSV = os.path.join(ROOT, "logs", "equity_curve.csv")
DRAWDOWN_CSV = os.path.join(ROOT, "logs", "drawdown_history.csv")
PLOT_PATH = os.path.join(ROOT, "reporting", "reports", "drawdown_curve.png")

# === Load Equity Curve ===
def load_equity_curve():
    if not os.path.exists(EQUITY_CSV):
        print("⚠️ No equity curve found. Run real_equity_tracker.py first.")
        return pd.DataFrame()
    df = pd.read_csv(EQUITY_CSV, parse_dates=["timestamp"] )
    return df

# === Compute Drawdown ===
def compute_drawdowns(equity_df):
    df = equity_df.copy()
    df = df.sort_values('timestamp')
    df['running_max'] = df['equity'].cummax()
    df['drawdown'] = (df['running_max'] - df['equity']) / df['running_max']
    return df[['timestamp', 'drawdown']]

# === Save Drawdown History ===
def save_drawdown(df_dd):
    os.makedirs(os.path.dirname(DRAWDOWN_CSV), exist_ok=True)
    df_dd.to_csv(DRAWDOWN_CSV, index=False)
    print(f"✅ Drawdown history saved to {DRAWDOWN_CSV}")

# === Plot Drawdown Curve ===
def plot_drawdown(df_dd):
    if df_dd.empty:
        print("⚠️ No drawdown data to plot.")
        return
    plt.figure(figsize=(10,5))
    plt.plot(df_dd['timestamp'], df_dd['drawdown']*100, label='Drawdown (%)')
    plt.title('Equity Drawdown Over Time')
    plt.xlabel('Time')
    plt.ylabel('Drawdown (%)')
    plt.grid(True)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()
    print(f"✅ Drawdown curve plot saved to {PLOT_PATH}")

# === Main ===
if __name__ == '__main__':
    equity_df = load_equity_curve()
    if not equity_df.empty:
        df_dd = compute_drawdowns(equity_df)
        save_drawdown(df_dd)
        plot_drawdown(df_dd)
    else:
        print("⚠️ Equity curve data missing; cannot compute drawdown.")
