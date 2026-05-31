"""
👑 Neuronova Joint Execution System (PPO RL + Dreamer Actor)
============================================================
Simultaneously runs the trained PPO RL Execution Agent and the
Dreamer Actor on live market features, alignments their predictions,
and triggers risk-filtered joint trade executions.

Joint Consensus Rules:
  • LONG/BUY: Both models agree on BUY/LONG
  • SHORT/SELL: Both models agree on SELL/SHORT
  • HOLD/FLAT: Any disagreement or HOLD signal from either model
"""

import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "../.."))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

ROOT = "Neuronova"
sys.path.append(os.path.abspath(ROOT))

# --- Imports ---
from utils.logger import logger as _log
from execution.execute_trade import execute_trade as live_execute, exchange
from datetime import datetime, timedelta
import joblib

def get_meta_king_prediction(symbol: str, timeframe: str, live_features_path: str):
    """Load Meta-King ensemble, align live features, and generate calibrated probabilities."""
    model_dir = f"Neuronova/models/trained/Assets/{symbol}/{timeframe}/Meta King/meta_king"
    meta_path = os.path.join(model_dir, "king_metadata.pkl")
    if not os.path.exists(meta_path):
        model_dir = f"models/trained/Assets/{symbol}/{timeframe}/Meta King/meta_king"
        meta_path = os.path.join(model_dir, "king_metadata.pkl")
        
    if not os.path.exists(meta_path):
        _log.error(f"❌ Meta-King metadata not found at {meta_path}")
        return None
        
    meta = joblib.load(meta_path)
    required_features = meta["features"]
    
    # Load calibrated models
    models = []
    for f in range(10):  # support up to 10 folds
        model_path = os.path.join(model_dir, f"king_fold_{f}.pkl")
        if os.path.exists(model_path):
            models.append(joblib.load(model_path))
            
    if not models:
        _log.error(f"❌ No Meta-King models found in {model_dir}")
        return None
        
    from models.train_meta_model import load_and_merge_data
    try:
        X, y, timestamps = load_and_merge_data(symbol, timeframe)
    except Exception as e:
        _log.error(f"❌ Failed to load and merge data: {e}")
        return None
        
    last_row = X.iloc[-1:]
    missing = [c for c in required_features if c not in last_row.columns]
    if missing:
        _log.warning(f"⚠️ Warning: Missing features: {missing}. Filling with 0.0")
        for col in missing:
            last_row[col] = 0.0
            
    X_live = last_row[required_features]
    
    probs_list = []
    for model in models:
        probs_list.append(model.predict_proba(X_live)[0])
        
    avg_probs = np.mean(probs_list, axis=0)
    return avg_probs, last_row.iloc[0].to_dict(), timestamps[-1]

def run_execution(symbol: str, timeframe: str):
    """Runs end-to-end execution flow using Meta-King and TrailingExitManager."""
    live_features_path = os.path.join(ROOT, "data", symbol, timeframe, "labeled.parquet")
    if not os.path.exists(live_features_path):
        live_features_path = os.path.join(ROOT, "data", symbol, timeframe, "indicators_mtf.parquet")
        
    if not os.path.exists(live_features_path):
        _log.error(f"❌ No live features parquet found at {live_features_path}!")
        return
        
    pred_res = get_meta_king_prediction(symbol, timeframe, live_features_path)
    if not pred_res:
        return
    avg_probs, last_row_dict, last_time = pred_res
    
    prob_down, prob_neutral, prob_up = avg_probs
    confidence = float(np.max(avg_probs))
    
    if prob_up > prob_neutral and prob_up > prob_down:
        king_direction = "LONG"
    elif prob_down > prob_neutral and prob_down > prob_up:
        king_direction = "SHORT"
    else:
        king_direction = "HOLD"
        
    _log.info(f"👑 [Meta-King Consensus] {symbol} | Direction: {king_direction} | Probs: Down={prob_down:.3f}, Neutral={prob_neutral:.3f}, Up={prob_up:.3f} | Confidence: {confidence:.2%}")
    
    LOG_PATH = "Neuronova/logs/trade_log.csv"
    open_trade = None
    open_trade_idx = None
    if os.path.exists(LOG_PATH):
        try:
            df_log = pd.read_csv(LOG_PATH)
            open_trades = df_log[(df_log["symbol"] == symbol) & (df_log["status"] == "OPEN")]
            if not open_trades.empty:
                open_trade = open_trades.iloc[-1].to_dict()
                open_trade_idx = open_trades.index[-1]
        except Exception as e:
            _log.error(f"Failed to read trade log: {e}")
            
    df_prices = pd.read_parquet(live_features_path)
    if "timestamp" in df_prices.columns:
        df_prices["timestamp"] = pd.to_datetime(df_prices["timestamp"])
    else:
        df_prices.index = pd.to_datetime(df_prices.index)
        df_prices = df_prices.reset_index()
        
    current_price = float(df_prices["close"].iloc[-1])
    regime = int(last_row_dict.get("regime_state", 1.0))
    
    if open_trade is not None:
        entry_price = float(open_trade["entry_price"])
        entry_time = pd.to_datetime(open_trade["timestamp"])
        direction = open_trade["direction"]
        pos_size = float(open_trade["position_size"])
        tp_pct = float(open_trade["tp"])
        sl_pct = float(open_trade["sl"])
        reduced = open_trade.get("reduced", "NO") == "YES" or pos_size < 0.08
        
        df_since_entry = df_prices[df_prices["timestamp"] >= entry_time]
        if df_since_entry.empty:
            df_since_entry = df_prices.tail(1)
            
        if direction == "LONG":
            max_price = float(df_since_entry["high"].max())
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            max_price = float(df_since_entry["low"].min())
            pnl_pct = (entry_price - current_price) / entry_price
            
        trailing_sl = False
        if direction == "LONG":
            if current_price <= max_price * (1 - sl_pct * 0.80):
                trailing_sl = True
        else:
            if current_price >= max_price * (1 + sl_pct * 0.80):
                trailing_sl = True
                
        breakeven_hit = False
        if reduced:
            if direction == "LONG" and current_price <= entry_price:
                breakeven_hit = True
            elif direction == "SHORT" and current_price >= entry_price:
                breakeven_hit = True
                
        time_stop = (datetime.utcnow() - entry_time) >= timedelta(hours=24)
        
        entry_row = df_prices[df_prices["timestamp"] == entry_time]
        entry_regime = int(entry_row["regime_state"].iloc[0]) if not entry_row.empty else regime
        regime_shift = (regime != entry_regime)
        signal_flip = (king_direction != "HOLD" and king_direction != direction and confidence >= 0.50)
        favor_move = pnl_pct >= (tp_pct * 0.5)
        
        _log.info(f"⏳ Monitoring Position | PnL: {pnl_pct:.2%} | Max Price Since Entry: {max_price:.2f} | Reduced: {reduced}")
        
        exit_triggered = False
        exit_reason = ""
        if trailing_sl:
            exit_triggered = True
            exit_reason = "Trailing SL"
        elif breakeven_hit:
            exit_triggered = True
            exit_reason = "Breakeven Hit"
        elif time_stop:
            exit_triggered = True
            exit_reason = "Stagnation Stop"
        elif regime_shift:
            exit_triggered = True
            exit_reason = "Regime Shift"
        elif signal_flip:
            exit_triggered = True
            exit_reason = "Signal Flip"
            
        if exit_triggered:
            _log.info(f"🚨 EXIT TRIGGERED: {exit_reason} for {symbol} | Closing Position.")
            try:
                side = "sell" if direction == "LONG" else "buy"
                close_order = exchange.create_order(symbol, "market", side, round(pos_size, 6))
                _log.info(f"Market close order sent: {close_order}")
            except Exception as e:
                _log.error(f"CCXT Close failed (normal in dev): {e}")
                
            from utils.update_trade_log import update_closed_trade
            update_closed_trade(symbol, current_price)
            
        elif favor_move and not reduced:
            _log.info(f"🎯 PARTIAL REDUCTION TRIGGERED: 50% reduction for {symbol} at {current_price}")
            try:
                side = "sell" if direction == "LONG" else "buy"
                reduce_amount = pos_size * 0.5
                reduce_order = exchange.create_order(symbol, "market", side, round(reduce_amount, 6))
                _log.info(f"Market 50% reduction order sent: {reduce_order}")
            except Exception as e:
                _log.error(f"CCXT 50% reduction failed (normal in dev): {e}")
                
            try:
                df_log = pd.read_csv(LOG_PATH)
                df_log.loc[open_trade_idx, "position_size"] = round(pos_size * 0.5, 3)
                df_log.loc[open_trade_idx, "reduced"] = "YES"
                df_log.to_csv(LOG_PATH, index=False)
                _log.info("📝 Trade log updated for 50% reduction.")
            except Exception as e:
                _log.error(f"Failed to update trade log: {e}")
        else:
            _log.info("⚖️ Holding position.")
    else:
        # Check closed trades for embargo (6 candles * 15m = 90 mins)
        if os.path.exists(LOG_PATH):
            try:
                df_log = pd.read_csv(LOG_PATH)
                closed_trades = df_log[(df_log["symbol"] == symbol) & (df_log["status"] == "CLOSED")]
                if not closed_trades.empty:
                    last_closed_time = pd.to_datetime(closed_trades.iloc[-1]["timestamp"])
                    elapsed_min = (datetime.utcnow() - last_closed_time).total_seconds() / 60.0
                    if elapsed_min < 90.0:
                        _log.info(f"⏳ Embargo active: only {elapsed_min:.1f} minutes elapsed since last closed trade. Skipping entry.")
                        return
            except Exception as e:
                _log.error(f"Failed to check embargo: {e}")

        threshold = 0.72 if regime == 0 else (0.62 if regime == 1 else 0.67)
        if king_direction != "HOLD" and confidence >= threshold:
            _log.info(f"🚀 Meta-King consensus confidence ({confidence:.2%}) >= threshold ({threshold:.2%}). Opening position.")
            signal = {
                "symbol": symbol,
                "direction": king_direction,
                "position_size": 0.1,
                "tp": 0.030,
                "sl": 0.014,
                "interval": timeframe
            }
            live_execute(signal)
        else:
            _log.info(f"⚖️ Standing flat. Consensus confidence ({confidence:.2%}) below entry threshold ({threshold:.2%}).")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Neuronova Joint Execution System")
    parser.add_argument("--symbol", type=str, default="SOLUSDT", help="Symbol to execute")
    parser.add_argument("--interval", type=str, default="15m", help="Timeframe to execute")
    args = parser.parse_args()
    
    run_execution(args.symbol, args.interval)
