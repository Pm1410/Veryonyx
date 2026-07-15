import os
import pandas as pd
import numpy as np

def load_equity_curve(name, date_range):
    df = pd.read_csv(f"reporting/{name}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    
    # We want a daily series of equity
    daily_equity = []
    for d in date_range:
        # Get the last trade on or before this day
        mask = df["timestamp"] <= d
        if mask.any():
            bal = df.loc[mask, "balance"].iloc[-1]
        else:
            bal = 10000.0  # Initial balance
        daily_equity.append(bal)
        
    series = pd.Series(daily_equity, index=date_range)
    return series

def get_top_drawdowns(equity_series, n=5):
    # Calculate running max
    running_max = equity_series.cummax()
    drawdowns = (equity_series - running_max) / running_max
    
    # Identify drawdown periods
    is_in_dd = drawdowns < 0
    dd_events = []
    
    # Simple peak-to-trough extraction
    peak_date = None
    trough_date = None
    max_dd = 0.0
    
    i = 0
    while i < len(drawdowns):
        if drawdowns.iloc[i] < 0:
            if peak_date is None:
                peak_date = drawdowns.index[i-1] if i > 0 else drawdowns.index[0]
            if drawdowns.iloc[i] < max_dd:
                max_dd = drawdowns.iloc[i]
                trough_date = drawdowns.index[i]
        else:
            if peak_date is not None:
                # We recovered
                dd_events.append({
                    "peak": peak_date,
                    "trough": trough_date,
                    "recovery": drawdowns.index[i],
                    "depth": max_dd
                })
                # Reset
                peak_date = None
                trough_date = None
                max_dd = 0.0
        i += 1
        
    # If currently in drawdown
    if peak_date is not None:
        dd_events.append({
            "peak": peak_date,
            "trough": trough_date,
            "recovery": "Active",
            "depth": max_dd
        })
        
    df_dd = pd.DataFrame(dd_events)
    if not df_dd.empty:
        df_dd = df_dd.sort_values("depth").head(n)
        return df_dd
    return pd.DataFrame()

def main():
    print("📈 Cross-Asset Portfolio & Correlation Simulator")
    print("==================================================")
    
    # Define date range for overlap
    start_date = pd.to_datetime("2022-06-26")
    end_date = pd.to_datetime("2026-05-04")
    date_range = pd.date_range(start_date, end_date, freq="D")
    
    print(f"🗓 Overlapping Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')} ({len(date_range)} days)")
    
    # Load equity curves
    bnb_eq = load_equity_curve("trade_log_king_meta_BNBUSDT_15m.csv", date_range)
    btc_eq = load_equity_curve("trade_log_king_meta_BTCUSDT_15m.csv", date_range)
    eth_eq = load_equity_curve("trade_log_king_meta_ETHUSDT_15m.csv", date_range)
    sol_eq = load_equity_curve("trade_log_king_meta_SOLUSDT_15m.csv", date_range)
    
    # Reconstruct daily returns
    bnb_ret = bnb_eq.pct_change().fillna(0.0)
    btc_ret = btc_eq.pct_change().fillna(0.0)
    eth_ret = eth_eq.pct_change().fillna(0.0)
    sol_ret = sol_eq.pct_change().fillna(0.0)
    
    # Create correlation matrix
    ret_df = pd.DataFrame({
        "BNB": bnb_ret,
        "BTC": btc_ret,
        "ETH": eth_ret,
        "SOL": sol_ret
    })
    corr_matrix = ret_df.corr()
    
    # Equal-weight portfolio returns
    port_ret = (bnb_ret + btc_ret + eth_ret + sol_ret) / 4.0
    # Portfolio equity starting with 10k
    port_eq = 10000.0 * (1 + port_ret).cumprod()
    
    # Portfolio stats
    def get_stats(eq, ret):
        total_ret = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0] * 100.0
        running_max = eq.cummax()
        dds = (eq - running_max) / running_max
        max_dd = dds.min() * 100.0
        
        # Sharpe (annualized, daily -> annual factor = sqrt(365))
        sharpe = np.sqrt(365) * (ret.mean() / ret.std()) if ret.std() > 0 else 0
        return total_ret, max_dd, sharpe
    
    bnb_tr, bnb_md, bnb_sh = get_stats(bnb_eq, bnb_ret)
    btc_tr, btc_md, btc_sh = get_stats(btc_eq, btc_ret)
    eth_tr, eth_md, eth_sh = get_stats(eth_eq, eth_ret)
    sol_tr, sol_md, sol_sh = get_stats(sol_eq, sol_ret)
    port_tr, port_md, port_sh = get_stats(port_eq, port_ret)
    
    print("\n📊 Daily Equity Returns Correlation Matrix:")
    print(corr_matrix.to_markdown())
    
    print("\n🏆 Portfolio Performance Comparison:")
    print(pd.DataFrame([
        {"Asset": "BNB (King Meta)", "Total Return %": f"{bnb_tr:+.2f}%", "Max DD %": f"{bnb_md:.2f}%", "Ann. Sharpe": f"{bnb_sh:.2f}"},
        {"Asset": "BTC (King Meta)", "Total Return %": f"{btc_tr:+.2f}%", "Max DD %": f"{btc_md:.2f}%", "Ann. Sharpe": f"{btc_sh:.2f}"},
        {"Asset": "ETH (King Meta)", "Total Return %": f"{eth_tr:+.2f}%", "Max DD %": f"{eth_md:.2f}%", "Ann. Sharpe": f"{eth_sh:.2f}"},
        {"Asset": "SOL (King Meta)", "Total Return %": f"{sol_tr:+.2f}%", "Max DD %": f"{sol_md:.2f}%", "Ann. Sharpe": f"{sol_sh:.2f}"},
        {"Asset": "Combined Portfolio (1/4 each)", "Total Return %": f"{port_tr:+.2f}%", "Max DD %": f"{port_md:.2f}%", "Ann. Sharpe": f"{port_sh:.2f}"}
    ]).to_markdown(index=False))
    
    # Top Drawdown periods for each
    print("\n🚨 BNB Top 3 Drawdown Periods:")
    bnb_dd = get_top_drawdowns(bnb_eq, n=3)
    if not bnb_dd.empty:
        bnb_dd["depth"] = bnb_dd["depth"] * 100.0
        print(bnb_dd.to_markdown(index=False))
        
    print("\n🚨 ETH Top 3 Drawdown Periods:")
    eth_dd = get_top_drawdowns(eth_eq, n=3)
    if not eth_dd.empty:
        eth_dd["depth"] = eth_dd["depth"] * 100.0
        print(eth_dd.to_markdown(index=False))
        
    print("\n🚨 SOL Top 3 Drawdown Periods:")
    sol_dd = get_top_drawdowns(sol_eq, n=3)
    if not sol_dd.empty:
        sol_dd["depth"] = sol_dd["depth"] * 100.0
        print(sol_dd.to_markdown(index=False))
        
    print("\n🚨 Combined Portfolio Top 3 Drawdown Periods:")
    port_dd = get_top_drawdowns(port_eq, n=3)
    if not port_dd.empty:
        port_dd["depth"] = port_dd["depth"] * 100.0
        print(port_dd.to_markdown(index=False))

if __name__ == "__main__":
    main()
