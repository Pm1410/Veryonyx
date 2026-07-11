"""
👑 King Meta Backtest Parameter Sweeper — HYPER-PERFORMANCE GRID SEARCH
========================================================================
Runs hyper-fast backtest parameter sweeps across multiple symbols,
generating optimal stop loss (SL) and take profit (TP) metrics.
Supports both static percentage sweeps and dynamic ATR multiplier sweeps.
"""

import os
import sys
import argparse
import logging
import json
import numpy as np
import pandas as pd

# Set up project paths relative to Neuronova root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from backtest.backtest_king import load_predictions, load_prices, simulate

def load_king_predictions(symbol, interval, model="king_meta"):
    return load_predictions(symbol, interval, model)


logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 📊 %(levelname)s: %(message)s")


def print_premium_table(results_df, sort_by, use_dynamic, model="king_meta"):
    """Prints a premium, perfectly aligned ASCII/Markdown table to console."""
    tp_label = "TP Mult" if use_dynamic else "TP %"
    sl_label = "SL Mult" if use_dynamic else "SL %"
    
    headers = [
        "Symbol", tp_label, sl_label, "R:R", "Return %", "Max DD %", 
        "Sharpe", "Sortino", "Win %", "Trades", "Avg PnL/Trade %"
    ]
    
    # Sort
    if sort_by == "sharpe":
        sorted_df = results_df.sort_values(by="Sharpe Ratio", ascending=False)
    elif sort_by == "return":
        sorted_df = results_df.sort_values(by="Total Return %", ascending=False)
    elif sort_by == "calmar":
        sorted_df = results_df.sort_values(by="Calmar Ratio", ascending=False)
    elif sort_by == "drawdown":
        sorted_df = results_df.sort_values(by="Max Drawdown %", ascending=True)
    else:
        sorted_df = results_df
        
    print("\n" + "═" * 125)
    print(f" 👑 {model.upper()} {'DYNAMIC ATR' if use_dynamic else 'STATIC'} SWEEP RESULTS (Sorted by: {sort_by.upper()})")
    print("═" * 125)
    
    # Print headers with formatting
    header_str = (
        f"║ {headers[0]:<9} │ {headers[1]:>7} │ {headers[2]:>7} │ {headers[3]:>6} │ "
        f"{headers[4]:>12} │ {headers[5]:>8} │ {headers[6]:>7} │ {headers[7]:>7} │ "
        f"{headers[8]:>7} │ {headers[9]:>6} │ {headers[10]:>15} ║"
    )
    print(header_str)
    print("╟" + "─" * 10 + "┼" + "─" * 9 + "┼" + "─" * 9 + "┼" + "─" * 8 + "┼" + "─" * 14 + "┼" + "─" * 10 + "┼" + "─" * 9 + "┼" + "─" * 9 + "┼" + "─" * 9 + "┼" + "─" * 8 + "┼" + "─" * 17 + "╢")
    
    for idx, row in sorted_df.iterrows():
        # Highlight best row (first in sorted) with a crown emoji
        prefix = "👑" if idx == sorted_df.index[0] else "  "
        symbol_display = f"{prefix} {row['Symbol']}"
        
        tp_val = f"{row['TP Value']:.2f}x" if use_dynamic else f"{row['TP Value']:.2f}%"
        sl_val = f"{row['SL Value']:.2f}x" if use_dynamic else f"{row['SL Value']:.2f}%"
        
        row_str = (
            f"║ {symbol_display:<9} │ {tp_val:>8} │ {sl_val:>8} │ {row['R:R']:>6.2f} │ "
            f"{row['Total Return %']:>+11.2f}% │ {row['Max Drawdown %']:>7.2f}% │ {row['Sharpe Ratio']:>7.2f} │ {row['Sortino Ratio']:>7.2f} │ "
            f"{row['Win Rate %']:>6.1f}% │ {row['Trades']:>6,} │ {row['Avg PnL/Trade %']:>+14.4f}% ║"
        )
        print(row_str)
        
    print("═" * 125 + "\n")


def run_sweep(symbols, interval, sl_range, tp_range, conf_min, sort_by, use_dynamic, walk_forward, model="king_meta"):
    all_results = []
    
    for symbol in symbols:
        try:
            pred_df = load_king_predictions(symbol, interval, model)
            price_df = load_prices(symbol, interval)
            
            # Load and calculate Veil-R metrics
            metrics_path = f"data/{symbol}/metrics/metrics.parquet"
            if os.path.exists(metrics_path):
                metrics_df = pd.read_parquet(metrics_path)
                if "timestamp" in metrics_df.columns:
                    metrics_df = metrics_df.set_index("timestamp")
                metrics_df.index = pd.to_datetime(metrics_df.index)
                
                # Calculate percentiles
                price_df["vol_percentile_30h"] = price_df["volume"].rolling(120).rank(pct=True)
                # Join open interest
                price_df = price_df.join(metrics_df[["sum_open_interest"]], how="left").ffill()
                oi = price_df["sum_open_interest"]
                price_df["oi_delta_percentile_30h"] = oi.pct_change().rolling(120).rank(pct=True)
                price_df = price_df.drop(columns=["sum_open_interest"])
                logging.info(f"✅ Added Veil-R metrics for {symbol}")
            else:
                logging.warning(f"⚠️ Metrics file not found at {metrics_path}. Veil-R metrics will be filled with defaults.")
                price_df["vol_percentile_30h"] = 1.0
                price_df["oi_delta_percentile_30h"] = 0.0
        except Exception as e:
            logging.error(f"❌ Failed to load data for {symbol}: {e}")
            continue
            
        logging.info(f"📈 Loaded datasets successfully. Starting simulation grid search...")
        
        if walk_forward:
            logging.info(f"🚶 Walk-Forward Optimization enabled for {symbol}")
            train_size = 30 * 96 # 30 days
            test_size = 7 * 96   # 7 days

            # ── FIX: Build a shared timeline from the INNER JOIN of pred and price ──
            # pred_df and price_df start at different dates (pred starts ~1yr later).
            # Slicing both by .iloc produces non-overlapping date ranges → 0 merged rows
            # → 0 trades. Instead, compute shared timestamps once and slice via .loc.
            shared_idx = pred_df.index.intersection(price_df.index)
            shared_pred  = pred_df.loc[shared_idx].sort_index()
            shared_price = price_df.loc[shared_idx].sort_index()
            total_candles = len(shared_idx)
            logging.info(f"📐 Shared timeline: {total_candles:,} rows ({shared_idx.min()} → {shared_idx.max()})")

            if total_candles < train_size + test_size:
                logging.warning(f"⚠️ Not enough shared data for walk-forward on {symbol}. Need {train_size + test_size}, got {total_candles}.")
                continue
            
            all_test_returns = []
            trade_count = 0
            
            for start_idx in range(0, total_candles - train_size - test_size + 1, test_size):
                train_end = start_idx + train_size
                test_end = train_end + test_size
                
                # Slice both frames from the SAME shared index → guaranteed overlap
                train_pred  = shared_pred.iloc[start_idx:train_end]
                train_price = shared_price.iloc[start_idx:train_end]
                
                test_pred  = shared_pred.iloc[train_end:test_end]
                test_price = shared_price.iloc[train_end:test_end]
                
                best_return = -9999
                best_tp, best_sl = tp_range[0], sl_range[0]
                
                for tp_param in tp_range:
                    for sl_param in sl_range:
                        try:
                            if use_dynamic:
                                stats = simulate(train_price, train_pred, conf_min=conf_min, use_dynamic=True, tp_mult=tp_param, sl_mult=sl_param)
                            else:
                                stats = simulate(train_price, train_pred, tp=tp_param, sl=sl_param, conf_min=conf_min, use_dynamic=False)
                            val = stats["return_pct"]
                            if val > best_return:
                                best_return = val
                                best_tp, best_sl = tp_param, sl_param
                        except Exception:
                            pass
                
                try:
                    if use_dynamic:
                        test_stats = simulate(test_price, test_pred, conf_min=conf_min, use_dynamic=True, tp_mult=best_tp, sl_mult=best_sl)
                    else:
                        test_stats = simulate(test_price, test_pred, tp=best_tp, sl=best_sl, conf_min=conf_min, use_dynamic=False)
                    all_test_returns.extend(test_stats["returns_list"])
                    trade_count += test_stats["num_trades"]
                    logging.info(f"Window {start_idx}-{train_end} | Best Params: TP={best_tp:.2f}, SL={best_sl:.2f} | OOS Return: {test_stats['return_pct']:+.2f}%")
                except Exception as e:
                    pass
            
            from backtest.backtest_king import sharpe, sortino
            total_return_pct = sum(all_test_returns) * 100
            
            all_results.append({
                "Symbol": symbol + " (WF)",
                "TP Value": 0, "SL Value": 0, "R:R": 0,
                "Total Return %": total_return_pct,
                "Max Drawdown %": 0.0, "Sharpe Ratio": sharpe(all_test_returns),
                "Sortino Ratio": sortino(all_test_returns),
                "Win Rate %": 0.0, "Calmar Ratio": 0.0,
                "Trades": trade_count, "Avg PnL/Trade %": (total_return_pct / max(trade_count, 1)),
                "TP Exits": 0, "SL Exits": 0, "Hold Exp Exits": 0, "Use Dynamic": use_dynamic
            })
            continue

        total_runs = len(sl_range) * len(tp_range)
        run_count = 0
        
        for tp_param in tp_range:
            for sl_param in sl_range:
                run_count += 1
                logging.info(f"🔄 [{run_count}/{total_runs}] Simulating: {'TP_mult' if use_dynamic else 'TP'}={tp_param:.3f} | {'SL_mult' if use_dynamic else 'SL'}={sl_param:.3f}")
                
                try:
                    if use_dynamic:
                        # ranges represent multipliers
                        stats = simulate(price_df, pred_df, conf_min=conf_min,
                                         use_dynamic=True, tp_mult=tp_param, sl_mult=sl_param)
                    else:
                        # ranges represent percentages
                        stats = simulate(price_df, pred_df, tp=tp_param, sl=sl_param, conf_min=conf_min,
                                         use_dynamic=False)
                                         
                    rr = tp_param / sl_param if sl_param > 0 else float("inf")
                    
                    all_results.append({
                        "Symbol": symbol,
                        "TP Value": tp_param * (1 if use_dynamic else 100),
                        "SL Value": sl_param * (1 if use_dynamic else 100),
                        "R:R": rr,
                        "Total Return %": stats["return_pct"],
                        "Max Drawdown %": stats["max_drawdown_pct"],
                        "Sharpe Ratio": stats["sharpe"],
                        "Sortino Ratio": stats["sortino"],
                        "Win Rate %": stats["winrate"],
                        "Calmar Ratio": stats["calmar"],
                        "Trades": stats["num_trades"],
                        "Avg PnL/Trade %": stats["avg_net_pnl_pct"],
                        "TP Exits": stats["tp_exits"],
                        "SL Exits": stats["sl_exits"],
                        "Hold Exp Exits": stats["hold_exp_exits"],
                        "Use Dynamic": use_dynamic
                    })
                except Exception as e:
                    logging.error(f"❌ Simulation failed for TP={tp_param}, SL={sl_param}: {e}")
                    
    if not all_results:
        logging.warning("⚠️ No sweep configurations completed successfully.")
        return
        
    df = pd.DataFrame(all_results)
    
    # Save sweep report
    report_dir = "reporting"
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"{model}_parameter_sweep_{'_'.join(symbols)}.csv")
    df.to_csv(report_path, index=False)
    logging.info(f"💾 Comprehensive parameter sweep report saved → {report_path}")
    
    # Print separate table per symbol for easy reading
    for symbol in symbols:
        symbol_df = df[df["Symbol"].str.startswith(symbol)]
        if not symbol_df.empty:
            # Save optimal config based on Max Profit (Total Return %)
            sorted_sym = symbol_df.sort_values(by="Total Return %", ascending=False)
            best_row = sorted_sym.iloc[0]
            
            config_dir = "config"
            os.makedirs(config_dir, exist_ok=True)
            config_path = os.path.join(config_dir, f"optimal_sl_tp_{model}_{symbol}.json")
            
            if use_dynamic:
                tp_val = float(best_row["TP Value"])
                sl_val = float(best_row["SL Value"])
            else:
                tp_val = float(best_row["TP Value"]) / 100.0
                sl_val = float(best_row["SL Value"]) / 100.0
                
            optimal_config = {
                "symbol": symbol,
                "model": model,
                "use_dynamic": bool(best_row["Use Dynamic"]),
                "tp": tp_val,
                "sl": sl_val,
                "expected_return_pct": float(best_row["Total Return %"]),
                "sharpe": float(best_row["Sharpe Ratio"])
            }
            with open(config_path, "w") as f:
                json.dump(optimal_config, f, indent=4)
            logging.info(f"💾 Optimal config saved → {config_path}")
            
            print_premium_table(symbol_df, sort_by, use_dynamic, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="👑 King Meta Backtest Parameter Sweeper")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT"],
                        help="List of symbols to sweep")
    parser.add_argument("--interval", type=str, default="15m",
                        help="Data interval")
    parser.add_argument("--model", type=str, default="king_meta",
                        help="Model key to sweep predictions for")
    parser.add_argument("--use-dynamic", action="store_true",
                        help="Perform sweep over dynamic ATR multipliers rather than static percentages")
    parser.add_argument("--sl-list", type=float, nargs="*", default=None,
                        help="Explicit list of SL values/multipliers (e.g. 1.5 2.0 3.0 4.0)")
    parser.add_argument("--tp-list", type=float, nargs="*", default=None,
                        help="Explicit list of TP values/multipliers (e.g. 1.0 1.5 2.0)")
    parser.add_argument("--sl-start", type=float, default=None,
                        help="Auto-range SL start")
    parser.add_argument("--sl-end", type=float, default=None,
                        help="Auto-range SL end")
    parser.add_argument("--sl-step", type=float, default=None,
                        help="Auto-range SL step size")
    parser.add_argument("--tp-start", type=float, default=None,
                        help="Auto-range TP start")
    parser.add_argument("--tp-end", type=float, default=None,
                        help="Auto-range TP end")
    parser.add_argument("--tp-step", type=float, default=None,
                        help="Auto-range TP step size")
    parser.add_argument("--conf-min", type=float, default=0.38,
                        help="Minimum confidence threshold. NOTE: king_meta ensemble produces "
                             "calibrated soft probabilities (mean~0.376, max~0.656 globally). "
                             "Use 0.38-0.42 for king_meta; 0.55-0.65 for single models.")
    parser.add_argument("--walk-forward", action="store_true",
                        help="Use walk-forward rolling window optimization")
    parser.add_argument("--sort-by", type=str, default="return",
                        choices=["sharpe", "return", "calmar", "drawdown"],
                        help="Metric to sort results by")
                        
    args = parser.parse_args()
    
    # Defaults depending on dynamic vs static mode
    if args.use_dynamic:
        sl_start = 1.0 if args.sl_start is None else args.sl_start
        sl_end = 6.0 if args.sl_end is None else args.sl_end
        sl_step = 0.5 if args.sl_step is None else args.sl_step
        
        tp_start = 1.0 if args.tp_start is None else args.tp_start
        tp_end = 4.0 if args.tp_end is None else args.tp_end
        tp_step = 0.5 if args.tp_step is None else args.tp_step
    else:
        sl_start = 0.01 if args.sl_start is None else args.sl_start
        sl_end = 0.045 if args.sl_end is None else args.sl_end
        sl_step = 0.005 if args.sl_step is None else args.sl_step
        
        tp_start = 0.01 if args.tp_start is None else args.tp_start
        tp_end = 0.02 if args.tp_end is None else args.tp_end
        tp_step = 0.005 if args.tp_step is None else args.tp_step
    
    # Determine Stop Loss range
    if args.sl_list:
        sl_range = [x/100 for x in args.sl_list]
    else:
        sl_range = np.arange(sl_start, sl_end + 1e-9, sl_step).tolist()
        
    # Determine Take Profit range
    if args.tp_list:
        tp_range = [x/100 for x in args.tp_list]
    else:
        tp_range = np.arange(tp_start, tp_end + 1e-9, tp_step).tolist()
        
    if args.use_dynamic:
        logging.info(f"👑 Dynamic Sweeper starting with ATR TP Multipliers: {[round(t, 2) for t in tp_range]}")
        logging.info(f"👑 Dynamic Sweeper starting with ATR SL Multipliers: {[round(s, 2) for s in sl_range]}")
    else:
        logging.info(f"👑 Static Sweeper starting with target TP list: {[round(t*100, 3) for t in tp_range]}%")
        logging.info(f"👑 Static Sweeper starting with target SL list: {[round(s*100, 3) for s in sl_range]}%")
        
    run_sweep(args.symbols, args.interval, sl_range, tp_range, args.conf_min, args.sort_by, args.use_dynamic, args.walk_forward, args.model)
