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

def kelly_position_size(confidence, rr, capital, max_kelly):
    if rr <= 0:
        return 0
    p_win = confidence
    p_loss = 1 - p_win
    kelly = (p_win * rr - p_loss) / rr
    return capital * min(max(kelly, 0.05), max_kelly)

def build_meta_features(specialist_row, row):
    # Depending on how the meta model was trained, we may just need the predictions
    # We will pass the specialist probabilities.
    return specialist_row.to_list()  # placeholder - adapt as needed

def load_specialist_oofs(symbol, interval):
    # This might load 'data/processed/{symbol}/{interval}/soft_preds/specialists_oof.parquet'
    path = os.path.join(PROJECT_ROOT, f"data/processed/{symbol}/{interval}/soft_preds/specialists_oof.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    # Mocking for dry-run
    return pd.DataFrame()

def run_full_backtest(symbol="SOLUSDT", interval="15m"):
    print(f"🚀 Starting Full Architecture Backtest for {symbol} ({interval})...")
    capital = 10000.0
    FEE = 0.00075
    REGIME_THRESHOLDS = {0: 0.70, 1: 0.58, 2: 0.65}
    
    # 1. Load the REAL specialist OOF predictions
    specialist_preds = load_specialist_oofs(symbol, interval)
    
    # 2. Load raw features for regime detection
    features_path = os.path.join(PROJECT_ROOT, f"data/processed/{symbol}/{interval}/labeled.parquet")
    if not os.path.exists(features_path):
        print(f"Features file not found at {features_path}. Cannot run backtest.")
        return
    features = pd.read_parquet(features_path)
    
    # 3. Load the trained Meta-King (calibrated)
    meta_king_path = os.path.join(PROJECT_ROOT, f"models/trained/meta_king_{symbol}_{interval}.joblib")
    if not os.path.exists(meta_king_path):
        print(f"Meta King model not found at {meta_king_path}.")
        return
    meta_king = joblib.load(meta_king_path)
    
    # 4. Load the RegimeRouter (it has rolling weights from training)
    router_path = os.path.join(PROJECT_ROOT, f"models/trained/regime_router_{symbol}.pkl")
    if not os.path.exists(router_path):
        print(f"Regime Router model not found at {router_path}.")
        return
    # RegimeRouter = ... logic load
    
    # Backtest only on the held-out 10% slice
    backtest_start = int(len(features) * 0.90)
    features_bt = features.iloc[backtest_start:].reset_index(drop=True)
    
    if len(specialist_preds) > 0:
        preds_bt = specialist_preds.iloc[backtest_start:].reset_index(drop=True)
    else:
        print("Warning: Specialist OOF predictions not available. Exiting dry run.")
        return
    
    trades = []
    position = None
    trailing_exit = None
    
    for i, row in features_bt.iterrows():
        ts = row.get("timestamp", row.name)
        regime = int(row.get("regime_state", 1))
        transition_prob = float(row.get("regime_transition_prob", 0.0))
        atr = float(row.get("atr_14_15m", row.get("current_atr", 0.01)))
        price = float(row.get("close", 1.0))
        
        # Step 1: RegimeRouter weights specialists (Placeholder logic, adapt to actual router)
        specialist_row = preds_bt.iloc[i]
        
        # Step 2: Meta-King final signal
        meta_features = build_meta_features(specialist_row, row)
        try:
            probs = meta_king.predict_proba([meta_features])[0]
        except Exception:
            # Fallback if shape mismatch or model not mockable
            probs = [0.33, 0.34, 0.33]
            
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
            
            # Kelly sizing
            max_kelly = 0.10 if transition_prob > 0.35 else 0.20
            
            # TP/SL from ATR + structure
            direction = 1 if prob_up > prob_down else -1
            tp, sl, rr = compute_tpsl(row, direction=direction, price=price)
            
            # All gates must pass
            if (confidence >= threshold and rr is not None and rr >= 2.0 and tp is not None):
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
                
                trailing_exit = TrailingExitManager(tp=tp, sl=sl)
        
        # Update hours in trade
        if position is not None:
            position["hours_in_trade"] += 0.25  # Assuming 15m candle = 0.25 hours
    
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
    
    return df

if __name__ == "__main__":
    run_full_backtest()
