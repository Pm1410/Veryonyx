"""
RL Execution Layer Backtest Engine — Blueprint-Aligned
=======================================================
Uses Meta-King's predictions for direction.
RL agent only controls execution timing + trade management.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# Config — MAX PROFIT MODE
START_BALANCE = 10000.0
FEE = 0.0012
MAX_POS_PCT = 0.50


def run_rl_backtest(symbol="SOLUSDT", interval="15m", tp_pct=0.030, sl_pct=0.014, pred_path=None):
    # ── Find prediction file ─────────────────────────────────────────────
    if pred_path is None:
        candidates = [
            f"Neuronova/models_trained/assets/{symbol}/{interval}/reinforcement_learning/feedbook/iter_1/predictions.parquet",
            f"Neuronova/models_trained/assets/{symbol}/{interval}/reinforcement_learning/feedbook/best_model/predictions.csv",
            f"models_trained/assets/{symbol}/{interval}/reinforcement_learning/feedbook/best_model/predictions.csv",
        ]
        for c in candidates:
            if os.path.exists(c):
                pred_path = c
                break
        if pred_path is None:
            print(f"❌ RL Predictions not found. Tried:\n" + "\n".join(f"  {c}" for c in candidates))
            return

    # ── Find price data ──────────────────────────────────────────────────
    prices_path_candidates = [
        f"Neuronova/data/{symbol}/{interval}/labeled.parquet",
        f"data/{symbol}/{interval}/labeled.parquet",
    ]
    prices_path = None
    for c in prices_path_candidates:
        if os.path.exists(c):
            prices_path = c
            break
    if prices_path is None:
        print("❌ Price data not found.")
        return

    # ── Find King predictions for signal ─────────────────────────────────
    king_candidates = [
        f"Neuronova/data/processed/{symbol}/{interval}/soft_preds/king_meta_oof.parquet",
        f"data/processed/{symbol}/{interval}/soft_preds/king_meta_oof.parquet",
    ]
    king_path = None
    for c in king_candidates:
        if os.path.exists(c):
            king_path = c
            break

    # ── Load data ────────────────────────────────────────────────────────
    print(f"📂 Loading predictions from: {pred_path}")
    try:
        preds = pd.read_parquet(pred_path)
    except Exception:
        preds = pd.read_csv(pred_path)

    prices = pd.read_parquet(prices_path)
    if "timestamp" not in prices.columns:
        prices = prices.reset_index()

    # Merge predictions with prices
    preds["timestamp"] = pd.to_datetime(preds["timestamp"])
    prices["timestamp"] = pd.to_datetime(prices["timestamp"])
    df = pd.merge(preds, prices, on="timestamp", how="inner").sort_values("timestamp").reset_index(drop=True)

    # Merge King predictions if available
    if king_path:
        king_df = pd.read_parquet(king_path)
        if "timestamp" not in king_df.columns:
            king_df = king_df.reset_index()
        king_df["timestamp"] = pd.to_datetime(king_df["timestamp"])
        king_cols = ["timestamp"] + [c for c in king_df.columns if c.startswith("prob_")]
        king_df = king_df[king_cols].drop_duplicates("timestamp")
        df = pd.merge(df, king_df, on="timestamp", how="left")
        print(f"👑 Loaded King predictions: {king_path}")

    print(f"🚀 Running RL Backtest on {symbol}-{interval} ({len(df)} candles)...")

    # ── Simulation State ─────────────────────────────────────────────────
    balance = START_BALANCE
    equity_curve = []
    trades = []

    pos = 0        # 1=long, -1=short, 0=flat
    entry_price = 0.0
    pos_size_usd = 0.0

    # Action map (new blueprint-aligned):
    # 0=HOLD, 1=EXECUTE KING SIGNAL, 2=CLOSE, 3=REDUCE, 4=HOLD-IN-POSITION

    for i, row in df.iterrows():
        action = int(row["action"])

        # ── Derive King signal ───────────────────────────────────────────
        p_up = float(row.get("prob_up", 0.33))
        p_dn = float(row.get("prob_down", 0.33))
        p_nt = float(row.get("prob_neutral", 0.33))
        conf = max(p_up, p_dn, p_nt)

        if p_up > p_dn and p_up > p_nt:
            king_signal = 1   # LONG
        elif p_dn > p_up and p_dn > p_nt:
            king_signal = -1  # SHORT
        else:
            king_signal = 0   # NEUTRAL

        # ── Intra-bar TP/SL ──────────────────────────────────────────────
        closed_this_bar = False
        if pos == 1:
            sl_price = entry_price * (1 - sl_pct)
            tp_price = entry_price * (1 + tp_pct)
            if row["low"] <= sl_price:
                net_pnl = (-sl_pct * pos_size_usd) - (pos_size_usd * FEE)
                balance += pos_size_usd + net_pnl
                trades.append({"type": "SL_LONG", "pnl": net_pnl, "ts": row["timestamp"]})
                pos = 0; closed_this_bar = True
            elif row["high"] >= tp_price:
                net_pnl = (tp_pct * pos_size_usd) - (pos_size_usd * FEE)
                balance += pos_size_usd + net_pnl
                trades.append({"type": "TP_LONG", "pnl": net_pnl, "ts": row["timestamp"]})
                pos = 0; closed_this_bar = True

        elif pos == -1:
            sl_price = entry_price * (1 + sl_pct)
            tp_price = entry_price * (1 - tp_pct)
            if row["high"] >= sl_price:
                net_pnl = (-sl_pct * pos_size_usd) - (pos_size_usd * FEE)
                balance += pos_size_usd + net_pnl
                trades.append({"type": "SL_SHORT", "pnl": net_pnl, "ts": row["timestamp"]})
                pos = 0; closed_this_bar = True
            elif row["low"] <= tp_price:
                net_pnl = (tp_pct * pos_size_usd) - (pos_size_usd * FEE)
                balance += pos_size_usd + net_pnl
                trades.append({"type": "TP_SHORT", "pnl": net_pnl, "ts": row["timestamp"]})
                pos = 0; closed_this_bar = True

        # ── Agent actions ────────────────────────────────────────────────
        if not closed_this_bar:

            # Action Masking: Force logical consistency
            if pos == 0:
                if action in [2, 3, 4]: 
                    action = 0
            else:
                if action in [0, 1]:
                    action = 4

            if action == 1 and pos == 0:
                # EXECUTE KING'S SIGNAL — only gate: King must be directional
                if king_signal != 0:
                    pos = king_signal
                    entry_price = row["close"]

                    # Aggressive Kelly sizing
                    p_win = p_up if king_signal == 1 else p_dn
                    rr = tp_pct / sl_pct if sl_pct > 0 else 3.0
                    kelly = (p_win * rr - (1 - p_win)) / rr
                    kelly_clipped = np.clip(kelly, 0.05, MAX_POS_PCT)
                    pos_size_usd = balance * kelly_clipped
                    balance -= pos_size_usd
                    trades.append({"type": f"OPEN_{'LONG' if king_signal==1 else 'SHORT'}", "pnl": 0, "ts": row["timestamp"]})

            elif action == 2 and pos != 0:
                # CLOSE
                pnl_pct = pos * (row["close"] - entry_price) / entry_price
                net_pnl = (pnl_pct * pos_size_usd) - (pos_size_usd * FEE)
                balance += pos_size_usd + net_pnl
                trades.append({"type": f"CLOSE_{'LONG' if pos==1 else 'SHORT'}", "pnl": net_pnl, "ts": row["timestamp"]})
                pos = 0

            elif action == 3 and pos != 0:
                # REDUCE 50%
                if pos_size_usd < (START_BALANCE * 0.05):
                    # Close entirely
                    pnl_pct = pos * (row["close"] - entry_price) / entry_price
                    net_pnl = (pnl_pct * pos_size_usd) - (pos_size_usd * FEE)
                    balance += pos_size_usd + net_pnl
                    trades.append({"type": f"CLOSE_{'LONG' if pos==1 else 'SHORT'}", "pnl": net_pnl, "ts": row["timestamp"]})
                    pos = 0
                else:
                    pnl_pct = pos * (row["close"] - entry_price) / entry_price
                    half = pos_size_usd * 0.5
                    net_pnl = (pnl_pct * half) - (half * FEE)
                    balance += half + net_pnl
                    pos_size_usd -= half
                    trades.append({"type": "REDUCE", "pnl": net_pnl, "ts": row["timestamp"]})

        # ── Track equity ─────────────────────────────────────────────────
        current_equity = balance
        if pos != 0 and entry_price > 0:
            unrealized = pos * (row["close"] - entry_price) / entry_price * pos_size_usd
            current_equity += pos_size_usd + unrealized
        equity_curve.append(current_equity)

    # ── Report ───────────────────────────────────────────────────────────
    if len(trades) == 0:
        print("⚠️ No trades executed by RL Agent.")
        return

    completed = [t for t in trades if t["pnl"] != 0]
    wins = [t for t in completed if t["pnl"] > 0]
    losses = [t for t in completed if t["pnl"] < 0]
    win_rate = len(wins) / len(completed) * 100 if completed else 0

    total_pnl = balance - START_BALANCE + (pos_size_usd if pos != 0 else 0)
    roi = (total_pnl / START_BALANCE) * 100

    eq = np.array(equity_curve)
    peak = np.maximum.accumulate(eq)
    drawdown = (peak - eq) / np.where(peak == 0, 1, peak)
    max_dd = drawdown.max() * 100

    # Action breakdown
    action_counts = preds["action"].value_counts().sort_index()

    # Trade type breakdown
    trade_types = pd.Series([t["type"] for t in trades]).value_counts()

    # Monthly Returns
    eq_s = pd.Series(equity_curve, index=df["timestamp"])
    monthly_eq = eq_s.resample("ME").last().dropna()
    monthly_ret = monthly_eq.pct_change() * 100
    avg_monthly = monthly_ret.mean()
    win_months = (monthly_ret > 0).sum()
    loss_months = (monthly_ret < 0).sum()

    print("\n" + "=" * 50)
    print("       👑 RL EXECUTION LAYER BACKTEST 👑")
    print("=" * 50)
    print(f"  Symbol:           {symbol}-{interval}")
    print(f"  Candles:          {len(df):,}")
    print(f"  Total Trades:     {len(completed)}")
    print(f"  Win Rate:         {win_rate:.1f}%")
    print(f"  Final Balance:    ${balance + (pos_size_usd if pos != 0 else 0):,.2f}")
    print(f"  Net PnL:          ${total_pnl:,.2f} ({roi:+.2f}%)")
    print(f"  Max Drawdown:     {max_dd:.2f}%")
    print("-" * 50)
    print(f"  Avg Monthly Ret:  {avg_monthly:+.2f}%")
    print(f"  Profitable Mths:  {win_months} / {win_months + loss_months} ({(win_months / max(1, win_months + loss_months) * 100):.1f}%)")
    print("-" * 50)
    print("  Action Distribution:")
    for a, c in action_counts.items():
        labels = {0: "HOLD", 1: "EXECUTE", 2: "CLOSE", 3: "REDUCE", 4: "HOLD-IN-POS"}
        print(f"    {labels.get(a, a)}: {c:,} ({c/len(preds)*100:.1f}%)")
    print("-" * 50)
    print("  Trade Types:")
    for t, c in trade_types.items():
        print(f"    {t}: {c}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL Execution Layer Backtester")
    parser.add_argument("--symbol", type=str, default="SOLUSDT")
    parser.add_argument("--interval", type=str, default="15m")
    parser.add_argument("--tp", type=float, default=0.030, help="Take profit percent (e.g. 0.030)")
    parser.add_argument("--sl", type=float, default=0.014, help="Stop loss percent (e.g. 0.014)")
    parser.add_argument("--pred_path", type=str, default=None, help="Specific predictions parquet/csv to backtest")
    args = parser.parse_args()

    run_rl_backtest(args.symbol, args.interval, args.tp, args.sl, args.pred_path)
