import os
import sys
import pandas as pd
import joblib
import numpy as np

# Ensure we can import Neuronova modules
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.backtest.backtest_trailing_manager import TrailingExitManager, compute_tpsl
from Neuronova.models.train_meta_model import load_and_merge_data

def kelly_position_size(confidence, rr, capital, max_kelly):
    if rr <= 0:
        return 0
    p_win = confidence
    p_loss = 1 - p_win
    kelly = (p_win * rr - p_loss) / rr
    return capital * min(max(kelly, 0.05), max_kelly)

def run_full_backtest(symbol="BTCUSDT", interval="15m", hardcoded_tpsl=False):
    print(f"🚀 Starting Full Architecture Backtest for {symbol} ({interval})...")
    capital = 10000.0
    FEE = 0.0002
    if symbol == "SOLUSDT":
        REGIME_THRESHOLDS = {0: 0.62, 1: 0.62, 2: 0.62}
        min_rr = 2.0
    else:
        REGIME_THRESHOLDS = {0: 0.72, 1: 0.65, 2: 0.72}
        min_rr = 2.0
    
    # 1. Load the REAL merged data (features + specialist OOF predictions)
    try:
        X, y, timestamps = load_and_merge_data(symbol, interval)
    except Exception as e:
        print(f"Failed to load and merge data: {e}. Cannot run backtest.")
        return
        
    # 2. Load all trained Meta-King folds for ensemble averaging
    king_base = os.path.join(PROJECT_ROOT, f"Neuronova/models/trained/Assets/{symbol}/{interval}/Meta King/meta_king")
    fold_models = []
    for fold in range(4):
        path = os.path.join(king_base, f"king_fold_{fold}.pkl")
        if os.path.exists(path):
            fold_models.append(joblib.load(path))
            
    if not fold_models:
        print(f"No Meta King models found in {king_base}.")
        return
    print(f"Loaded {len(fold_models)} King fold(s) for ensemble.")
    
    # Backtest only on the held-out 10% slice
    backtest_start = int(len(X) * 0.90)
    X_bt = X.iloc[backtest_start:].reset_index(drop=True)
    timestamps_bt = timestamps[backtest_start:]
    
    trades = []
    position = None
    trailing_exit = None
    
    # Generate Meta-King predictions in bulk for speed
    print("Generating Meta-King predictions...")
    try:
        expected_cols = fold_models[0].feature_names_in_ if hasattr(fold_models[0], "feature_names_in_") else X_bt.columns
        X_bt_filtered = X_bt[expected_cols]
        
        # Average predictions across all folds
        probs_all = np.mean([m.predict_proba(X_bt_filtered) for m in fold_models], axis=0)
        raw_probs = probs_all
    except Exception as e:
        print(f"Error predicting with Meta King: {e}")
        probs_all = np.full((len(X_bt), 3), 0.33)
        raw_probs = np.full((len(X_bt), 3), 0.33)
        
    for i, row in X_bt.iterrows():
        ts = timestamps_bt[i] if i < len(timestamps_bt) else row.name
        regime = int(row.get("latent_regime", 1))
        transition_prob = float(row.get("regime_transition_prob", 0.0))
        # Try different possible ATR column names or keys
        atr_val = row.get("atr_14")
        if atr_val is None or pd.isna(atr_val):
            atr_val = row.get("atr_14_15m")
        if atr_val is None or pd.isna(atr_val):
            atr_val = row.get("current_atr")
        if atr_val is None or pd.isna(atr_val):
            atr_val = 0.01
        atr = float(atr_val)
        price = float(row.get("close", 1.0))
        
        # Step 2: Meta-King final signal
        probs = probs_all[i]
            
        prob_up, prob_neutral, prob_down = probs[2], probs[1], probs[0]
        confidence = max(prob_up, prob_down)
        
        # Step 3: Exit check first (if in position)
        if position is not None and trailing_exit is not None:
            exit_signal, reason = trailing_exit.check_exit(
                trade=position,
                current_features=row,
                current_price=price
            )
            
            if exit_signal in ("CLOSE", "REDUCE_50%"):
                pnl = (price - position["entry_price"]) / position["entry_price"]
                pnl *= position["direction"]
                pnl -= FEE * 2  # round trip fee
                
                trades.append({
                    "entry_time":  position["entry_time"],
                    "exit_time":   ts,
                    "direction":   position["direction"],
                    "entry_price": position["entry_price"],
                    "exit_price":  price,
                    "pnl":         pnl,
                    "exit_reason": reason,
                    "regime":      position["entry_regime"],
                    "confidence":  position["entry_confidence"],
                })
                position = None
                trailing_exit = None
        
        # Step 4: Entry check (if flat)
        if position is None:
            threshold = REGIME_THRESHOLDS.get(regime, 0.65)
            
            # Regime-conditional base Cap: Bearish/Bullish get 0.25, Neutral gets 0.20
            # Scale down base cap if transition probability is high (noisy regime change incoming)
            base_cap = 0.25 if regime in (0, 2) else 0.20
            max_kelly = base_cap * 0.5 if transition_prob > 0.35 else base_cap
            
            # TP/SL from ATR + structure
            direction = 1 if prob_up > prob_down else -1
            if hardcoded_tpsl:
                if symbol == "SOLUSDT":
                    tp, sl, rr = 0.025, 0.005, 5.0
                elif symbol == "ETHUSDT":
                    tp, sl, rr = 0.020, 0.005, 4.0
                elif symbol == "BTCUSDT":
                    tp, sl, rr = 0.020, 0.005, 4.0
                else:
                    tp, sl, rr = compute_tpsl(row, direction=direction, price=price, symbol=symbol, interval=interval)
            else:
                tp, sl, rr = compute_tpsl(row, direction=direction, price=price, symbol=symbol, interval=interval)
            
            # Signal Stacking (HTF Trend Filter)
            close_1h = float(row.get("close_1h", price))
            ema_1h   = float(row.get("ema_50_1h", price))
            trend_aligned = (direction == 1 and close_1h > ema_1h) or (direction == -1 and close_1h < ema_1h)

            # All gates must pass
            if (confidence >= threshold and rr is not None and rr >= min_rr and tp is not None and trend_aligned):
                size = kelly_position_size(confidence, rr, capital, max_kelly)
                
                position = {
                    "entry_time":       ts,
                    "entry_price":      price,
                    "direction":        direction,
                    "size":             size,
                    "entry_confidence": confidence,
                    "entry_regime":     regime,
                    "entry_atr":        atr,
                    "tp":               tp,
                    "sl":               sl,
                    "hours_in_trade":   0,
                }
                
                trailing_exit = TrailingExitManager(tp=tp, sl=sl, symbol=symbol, interval=interval)
        
        # Update hours in trade
        if position is not None:
            position["hours_in_trade"] += 0.25  # Assuming 15m candle = 0.25 hours

    # === DIAGNOSTICS ===
    print("\n=== CONFIDENCE DISTRIBUTION ===")
    try:
        print(f"Raw  | max: {raw_probs.max(axis=1).max():.3f} | mean: {raw_probs.max(axis=1).mean():.3f} | >0.70: {(raw_probs.max(axis=1)>0.70).mean():.1%}")
        print(f"Cal  | max: {probs_all.max(axis=1).max():.3f}  | mean: {probs_all.max(axis=1).mean():.3f} | >0.70: {(probs_all.max(axis=1)>0.70).mean():.1%}")
    except Exception as e:
        print(f"Could not calculate distribution: {e}")

    print(f"\n=== REGIME DISTRIBUTION ===")
    print(X_bt["latent_regime"].value_counts(normalize=True))

    if len(X_bt) > 100:
        sample_row = X_bt.iloc[100]
        tp, sl, rr = compute_tpsl(sample_row, direction=1, price=float(sample_row.get("close", 1.0)))
        print(f"\n=== SAMPLE TP/SL ===")
        # Try different possible ATR column names or keys
        atr_val = sample_row.get("atr_14")
        if atr_val is None or pd.isna(atr_val):
            atr_val = sample_row.get("atr_14_15m")
        if atr_val is None or pd.isna(atr_val):
            atr_val = sample_row.get("current_atr")
        if atr_val is None or pd.isna(atr_val):
            atr_val = 0.0
        print(f"ATR: {float(atr_val):.4f}")
    
    if len(trades) > 0:
        return analyze_trades(trades)
    else:
        print("No trades executed during backtest.")
        return None

def analyze_trades(trades):
    df = pd.DataFrame(trades)
    
    # Core metrics
    total_return   = df["pnl"].sum()
    win_rate       = (df["pnl"] > 0).mean()
    
    gross_profit = df[df["pnl"]>0]["pnl"].sum()
    gross_loss = abs(df[df["pnl"]<0]["pnl"].sum())
    profit_factor  = gross_profit / gross_loss if gross_loss != 0 else float('inf')
    
    # Risk metrics  
    cumulative     = (1 + df["pnl"]).cumprod()
    rolling_max    = cumulative.cummax()
    drawdown       = (cumulative - rolling_max) / rolling_max
    max_drawdown   = drawdown.min()
    
    # Quality metrics
    avg_winner     = df[df["pnl"]>0]["pnl"].mean() if len(df[df["pnl"]>0]) > 0 else 0
    avg_loser      = df[df["pnl"]<0]["pnl"].mean() if len(df[df["pnl"]<0]) > 0 else 0
    rr_achieved    = abs(avg_winner / avg_loser) if avg_loser != 0 else float('inf')
    
    # Exit reason breakdown — tells you WHERE alpha comes from
    exit_analysis  = df.groupby("exit_reason")["pnl"].agg(["count","mean","sum"])
    
    # Regime breakdown — tells you which regime is making money
    regime_analysis = df.groupby("regime")["pnl"].agg(["count","mean","sum"])
    
    # Confidence bracket analysis — validates your threshold
    df["conf_bucket"] = pd.cut(df["confidence"], bins=[0.55,0.60,0.65,0.70,0.75,0.80,1.0])
    conf_analysis = df.groupby("conf_bucket")["pnl"].agg(["count","mean","sum"])
    
    print(f"\n=== FULL ARCHITECTURE BACKTEST RESULTS ===")
    print(f"Total Return:     {total_return:.2%}")
    print(f"Win Rate:         {win_rate:.2%}")
    print(f"Profit Factor:    {profit_factor:.2f}")
    print(f"Max Drawdown:     {max_drawdown:.2%}")
    print(f"Avg Winner:       {avg_winner:.2%}")
    print(f"Avg Loser:        {avg_loser:.2%}")
    print(f"R:R Achieved:     {rr_achieved:.2f}")
    print(f"\nBy Exit Reason:\n{exit_analysis}")
    print(f"\nBy Regime:\n{regime_analysis}")
    print(f"\nBy Confidence:\n{conf_analysis}")
    
    # === CONFIDENCE SPLIT ===
    low_conf  = df[df["confidence"].between(0.65, 0.70, inclusive="right")]
    high_conf = df[df["confidence"] > 0.70]
    
    low_pf = low_conf[low_conf.pnl>0].pnl.sum() / abs(low_conf[low_conf.pnl<0].pnl.sum()) if len(low_conf[low_conf.pnl<0]) > 0 else float('inf')
    high_pf = high_conf[high_conf.pnl>0].pnl.sum() / abs(high_conf[high_conf.pnl<0].pnl.sum()) if len(high_conf[high_conf.pnl<0]) > 0 else float('inf')
    
    print(f"\n=== CONFIDENCE SPLIT ===")
    print(f"Low  (0.65-0.70]: {len(low_conf)} trades | PF: {low_pf:.2f} | Mean PnL: {low_conf.pnl.mean():.3%}")
    print(f"High (0.70+):     {len(high_conf)} trades | PF: {high_pf:.2f} | Mean PnL: {high_conf.pnl.mean():.3%}")
    
    return df


def build_expected_pnl_table(
    backtest_trades_df: pd.DataFrame,
    symbol: str = "BTCUSDT",
    output_path: str = None,
) -> pd.DataFrame:
    """
    Groups Phase 10/11 backtest trades by regime + confidence bucket.
    Saves a lookup table used at paper trading entry time to populate
    the backtest_expected_pnl field in the trade log.

    Call once after run_full_backtest() completes. Re-run if model is retrained.
    """
    if output_path is None:
        output_path = os.path.join(PROJECT_ROOT, "Neuronova", "logs", f"backtest_expected_pnl_table_{symbol}.csv")
    df = backtest_trades_df.copy()

    # Bucket confidence into the 4 bands used during paper trading
    df["conf_bucket"] = pd.cut(
        df["confidence"],
        bins=[0.65, 0.70, 0.75, 0.80, 1.0],
        labels=["0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80+"],
        right=True,
        include_lowest=False,
    )

    table = (
        df.groupby(["regime", "conf_bucket"], observed=True)["pnl"]
        .agg(
            mean_pnl="mean",
            median_pnl="median",
            count="count",
            win_rate=lambda x: (x > 0).mean(),
        )
        .reset_index()
    )

    out_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else "."
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(output_path, index=False)
    print(f"✅ Expected PnL table saved: {output_path} ({len(table)} rows)")
    return table


def get_expected_pnl(regime: int, confidence: float, table: pd.DataFrame) -> float:
    """
    Looks up expected mean PnL from the pre-computed backtest_expected_pnl_table.
    Returns 0.0 if no matching row found (e.g., new regime/confidence combination).

    Args:
        regime:     Integer regime label (0, 1, or 2).
        confidence: Meta-King confidence score (0.0-1.0).
        table:      DataFrame from build_expected_pnl_table() or loaded from CSV.

    Returns:
        Mean PnL from backtest for this regime/confidence bucket, or 0.0 if unknown.
    """
    bins = [0.65, 0.70, 0.75, 0.80, 1.0]
    labels = ["0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80+"]
    conf_bucket = None
    for i in range(len(bins) - 1):
        if bins[i] < confidence <= bins[i + 1]:
            conf_bucket = labels[i]
            break

    if conf_bucket is None:
        return 0.0

    row = table[
        (table["regime"] == regime) & (table["conf_bucket"] == conf_bucket)
    ]
    if len(row) == 0:
        return 0.0
    return float(row["mean_pnl"].iloc[0])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Full Architecture Backtest")
    parser.add_argument("--symbol", type=str, default="BTCUSDT", help="Trading symbol (e.g. BTCUSDT, ETHUSDT, SOLUSDT)")
    parser.add_argument("--interval", type=str, default="15m", help="Candle interval (e.g. 15m)")
    parser.add_argument("--hardcoded_tpsl", action="store_true", help="Use hardcoded tight TPSL")
    args = parser.parse_args()

    result_df = run_full_backtest(args.symbol, args.interval, args.hardcoded_tpsl)
    if result_df is not None:
        build_expected_pnl_table(result_df, symbol=args.symbol)

