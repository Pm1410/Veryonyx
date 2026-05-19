import os
import pandas as pd

# === Config ===
ROOT = "Neuronova"
BACKTEST_SUMMARY = os.path.join(ROOT, "reporting", "backtest_summary.csv")
LIVE_LOG = os.path.join(ROOT, "logs", "trade_log.csv")
LEADERBOARD_PATH = os.path.join(ROOT, "reporting", "leaderboard.csv")

# === Load Data ===
def load_backtest():
    if os.path.exists(BACKTEST_SUMMARY):
        df = pd.read_csv(BACKTEST_SUMMARY)
        return df
    return pd.DataFrame()


def load_live():
    if os.path.exists(LIVE_LOG):
        df = pd.read_csv(LIVE_LOG, parse_dates=["timestamp"] )
        df_closed = df[df['status']=='CLOSED']
        df_closed['pnl_pct'] = df_closed['pnl_pct'].astype(float)
        summary = df_closed.groupby('symbol').agg(
            total_trades=('pnl_pct','count'),
            winrate=('pnl_pct', lambda x: (x>0).mean()),
            total_return_pct=('pnl_pct', 'sum'),
            avg_return_pct=('pnl_pct','mean'),
            max_drawdown_pct=( 'pnl_pct', lambda x: (x.cumsum().cummax() - x.cumsum()).max() * 100)
        ).reset_index()
        summary['model'] = 'live_trades'
        return summary
    return pd.DataFrame()

# === Generate Leaderboard ===
def generate_leaderboard():
    backtest = load_backtest()
    live = load_live()

    # Ensure backtest has consistent columns
    if not backtest.empty:
        # backtest_summary: symbol, interval, model, return_pct, winrate, drawdown, trades
        backtest = backtest.rename(columns={'return_pct':'total_return_pct','drawdown':'max_drawdown_pct','trades':'total_trades'})
        backtest['model'] = backtest['model'].astype(str)
        backtest['avg_return_pct'] = backtest['total_return_pct'] / backtest['total_trades']
        backtest['winrate'] = backtest['winrate']
        cols = ['symbol','model','total_trades','winrate','total_return_pct','avg_return_pct','max_drawdown_pct']
        backtest = backtest[cols]

    # Combine
    df_all = pd.concat([backtest, live], ignore_index=True, sort=False)

    # Rank by total_return_pct
    df_all['rank_return'] = df_all['total_return_pct'].rank(ascending=False)
    df_all['rank_sharpe'] = df_all['winrate'].rank(ascending=False)

    df_all = df_all.sort_values(['rank_return','rank_sharpe'])
    df_all.to_csv(LEADERBOARD_PATH, index=False)
    print(f"✅ Leaderboard saved to {LEADERBOARD_PATH}")
    print(df_all)

# === Main ===
if __name__ == '__main__':
    generate_leaderboard()
