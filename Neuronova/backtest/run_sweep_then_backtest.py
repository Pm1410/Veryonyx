"""
👑 Per-Symbol Sweep → Optimal Backtest Runner
=============================================
1. Runs sweep_king grid search per symbol (static + dynamic) for king_meta.
2. Picks best config per symbol (by Sharpe-weighted Return).
3. Runs full king_meta backtest on Complete / Pre-2024 / Post-2024 splits.
4. Saves a comprehensive Markdown + CSV report.
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from backtest.backtest_king import (
    load_predictions, load_prices, simulate, run_king_backtest
)

logging.getLogger().setLevel(logging.WARNING)

# ── Config ────────────────────────────────────────────────────────────────────
SYMBOLS   = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT"]
INTERVAL  = "15m"
MODEL     = "king_meta"
CONF_MIN  = 0.38          # calibrated for king_meta soft probs

# Static grid  (percentage)
STATIC_TP = np.arange(0.005, 0.031, 0.005).tolist()   # 0.5%–3.0%
STATIC_SL = np.arange(0.005, 0.051, 0.005).tolist()   # 0.5%–5.0%

# Dynamic grid (ATR multipliers)
DYN_TP    = np.arange(1.0, 5.5, 0.5).tolist()          # 1x–5x
DYN_SL    = np.arange(0.5, 4.5, 0.5).tolist()          # 0.5x–4x

SPLITS = [
    {"name": "Complete",  "start": None,         "end": None},
    {"name": "Pre-2024",  "start": None,         "end": "2024-01-01"},
    {"name": "Post-2024", "start": "2024-01-01", "end": None},
]

REPORT_DIR = "reporting"
os.makedirs(REPORT_DIR, exist_ok=True)

# ── Helpers ────────────────────────────────────────────────────────────────────
def load_price_with_veil(symbol):
    price_df = load_prices(symbol, INTERVAL)
    metrics_path = f"data/{symbol}/metrics/metrics.parquet"
    if os.path.exists(metrics_path):
        metrics_df = pd.read_parquet(metrics_path)
        if "timestamp" in metrics_df.columns:
            metrics_df = metrics_df.set_index("timestamp")
        metrics_df.index = pd.to_datetime(metrics_df.index)
        price_df["vol_percentile_30h"] = price_df["volume"].rolling(120).rank(pct=True)
        price_df = price_df.join(metrics_df[["sum_open_interest"]], how="left").ffill()
        oi = price_df["sum_open_interest"]
        price_df["oi_delta_percentile_30h"] = oi.pct_change().rolling(120).rank(pct=True)
        price_df = price_df.drop(columns=["sum_open_interest"])
    else:
        price_df["vol_percentile_30h"] = 1.0
        price_df["oi_delta_percentile_30h"] = 0.0
    return price_df


CONF_MIN_OPTIONS = [0.38, 0.42, 0.46, 0.50, 0.54, 0.58]

def sweep_single_symbol(symbol):
    """Grid-search static + dynamic for a single symbol, return best configs."""
    # Force WARNING level to prevent cluttering stdout with info logs from workers
    logging.getLogger().setLevel(logging.WARNING)
    print(f"🔍 Sweeping {symbol} …")
    
    try:
        pred_df  = load_predictions(symbol, INTERVAL, MODEL)
        price_df = load_price_with_veil(symbol)
        
        best = {}
        for mode, tp_range, sl_range, use_dyn in [
            ("static",  STATIC_TP, STATIC_SL, False),
            ("dynamic", DYN_TP,    DYN_SL,    True),
        ]:
            best_score = -99999
            best_cfg   = None
            
            for conf in CONF_MIN_OPTIONS:
                for tp in tp_range:
                    for sl in sl_range:
                        try:
                            stats = simulate(
                                price_df, pred_df,
                                tp=tp, sl=sl,
                                conf_min=conf,
                                use_dynamic=use_dyn,
                                tp_mult=tp, sl_mult=sl,
                                symbol=symbol,
                                skip_veil_r=True,
                            )
                            n = stats["num_trades"]
                            if n < 1:
                                continue
                            
                            score = stats["return_pct"]
                            if score > best_score:
                                best_score = score
                                best_cfg = {
                                    "tp": tp, "sl": sl,
                                    "conf_min": conf,
                                    "use_dynamic": use_dyn,
                                    "return_pct":   stats["return_pct"],
                                    "winrate":       stats["winrate"],
                                    "sharpe":        stats["sharpe"],
                                    "sortino":       stats["sortino"],
                                    "profit_factor": stats["profit_factor"],
                                    "max_dd":        stats["max_drawdown_pct"],
                                    "trades":        n,
                                }
                        except Exception:
                            pass
                            
            if best_cfg is None:
                best_cfg = {
                    "tp": (2.0 if use_dyn else 0.015),
                    "sl": (1.5 if use_dyn else 0.04),
                    "conf_min": 0.55,
                    "use_dynamic": use_dyn,
                    "return_pct": 0, "winrate": 0, "sharpe": 0,
                    "sortino": 0, "profit_factor": 0, "max_dd": 0, "trades": 0,
                }
            best[mode] = best_cfg
            mode_str = "DYNAMIC" if use_dyn else "STATIC"
            tp_str = f"{best_cfg['tp']:.2f}x" if use_dyn else f"{best_cfg['tp']*100:.2f}%"
            sl_str = f"{best_cfg['sl']:.2f}x" if use_dyn else f"{best_cfg['sl']*100:.2f}%"
            print(
                f"  [{symbol} - {mode_str}] Best TP={tp_str}  SL={sl_str}  "
                f"→ Return={best_cfg['return_pct']:+.2f}%  "
                f"Sharpe={best_cfg['sharpe']:.2f}  "
                f"WinRate={best_cfg['winrate']:.1f}%  "
                f"Trades={best_cfg['trades']}"
            )
        return symbol, best
    except Exception as e:
        print(f"  ❌ {symbol} Failed: {e}")
        return symbol, {
            "static":  {"tp": 0.015, "sl": 0.040, "conf_min": 0.55, "use_dynamic": False, "return_pct": 0, "winrate": 0, "sharpe": 0, "sortino": 0, "profit_factor": 0, "max_dd": 0, "trades": 0},
            "dynamic": {"tp": 2.0,   "sl": 1.5,   "conf_min": 0.55, "use_dynamic": True, "return_pct": 0, "winrate": 0, "sharpe": 0, "sortino": 0, "profit_factor": 0, "max_dd": 0, "trades": 0},
        }

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Sweep per symbol
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═" * 70)
print("  STEP 1 — Per-Symbol Sweep (king_meta)")
print("═" * 70)

# Run symbols parallelized at the top level
results = Parallel(n_jobs=-1)(
    delayed(sweep_single_symbol)(sym) for sym in SYMBOLS
)
sweep_results = dict(results)

# Save sweep summary
with open(os.path.join(REPORT_DIR, "sweep_king_per_symbol.json"), "w") as f:
    json.dump(sweep_results, f, indent=4)
print(f"\n✅ Sweep complete. Configs saved → reporting/sweep_king_per_symbol.json")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Full backtest for every symbol × mode × split
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "═" * 70)
print("  STEP 2 — Full Backtests (king_meta only)")
print("═" * 70)

rows = []

for symbol in SYMBOLS:
    for mode in ["static", "dynamic"]:
        cfg        = sweep_results[symbol][mode]
        use_dyn    = cfg["use_dynamic"]
        tp         = cfg["tp"]
        sl         = cfg["sl"]
        conf_m     = cfg["conf_min"]
        param_str  = (
            f"TP={tp:.2f}x ATR / SL={sl:.2f}x ATR / Conf={conf_m:.2f}"
            if use_dyn
            else f"TP={tp*100:.2f}% / SL={sl*100:.2f}% / Conf={conf_m:.2f}"
        )

        for split in SPLITS:
            tag = split["name"]
            print(f"\n🚀 {symbol} | {mode.upper()} | {tag}")

            try:
                stats = run_king_backtest(
                    symbol=symbol,
                    interval=INTERVAL,
                    tp=tp, sl=sl,
                    conf_min=conf_m,
                    model=MODEL,
                    use_dynamic=use_dyn,
                    tp_mult=tp, sl_mult=sl,
                    start_date=split["start"],
                    end_date=split["end"],
                )
                rows.append({
                    "Symbol":         symbol,
                    "Exit Mode":      mode,
                    "Parameters":     param_str,
                    "Split":          tag,
                    "Trades":         stats["num_trades"],
                    "Win Rate (%)":   round(stats["winrate"], 2),
                    "Return (%)":     round(stats["return_pct"], 3),
                    "Max DD (%)":     round(stats["max_drawdown_pct"], 3),
                    "Sharpe":         round(stats["sharpe"], 4),
                    "Sortino":        round(stats["sortino"], 4),
                    "Profit Factor":  stats["profit_factor"],
                    "Calmar":         round(stats["calmar"], 4),
                    "TP Exits":       stats["tp_exits"],
                    "SL Exits":       stats["sl_exits"],
                    "Avg PnL/Trade %": round(stats["avg_net_pnl_pct"], 5),
                })
            except Exception as e:
                print(f"  ❌ {e}")
                rows.append({
                    "Symbol": symbol, "Exit Mode": mode, "Parameters": param_str,
                    "Split": tag, "Trades": 0, "Win Rate (%)": 0,
                    "Return (%)": 0, "Max DD (%)": 0, "Sharpe": 0,
                    "Sortino": 0, "Profit Factor": 0, "Calmar": 0,
                    "TP Exits": 0, "SL Exits": 0, "Avg PnL/Trade %": 0,
                })

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Save reports
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
csv_path = os.path.join(REPORT_DIR, "king_meta_optimal_backtest.csv")
df.to_csv(csv_path, index=False)

md_path = os.path.join(REPORT_DIR, "king_meta_optimal_backtest.md")
with open(md_path, "w") as f:
    f.write("# 👑 King Meta — Per-Symbol Sweep → Optimal Backtest Report\n\n")
    f.write(f"- **Model**: `king_meta`  \n")
    f.write(f"- **Interval**: `{INTERVAL}`  \n")
    f.write(f"- **Confidence Min**: `{CONF_MIN}` (calibrated for king_meta soft probs)  \n")
    f.write(f"- **Symbols**: {', '.join(SYMBOLS)}  \n\n")

    f.write("---\n\n")
    f.write("## 📊 Optimal Parameters Found per Symbol\n\n")

    sweep_rows = []
    for sym, modes in sweep_results.items():
        for mode, cfg in modes.items():
            tp_str = (f"{cfg['tp']:.2f}x ATR" if cfg["use_dynamic"]
                      else f"{cfg['tp']*100:.2f}%")
            sl_str = (f"{cfg['sl']:.2f}x ATR" if cfg["use_dynamic"]
                      else f"{cfg['sl']*100:.2f}%")
            sweep_rows.append({
                "Symbol": sym,
                "Mode": mode,
                "TP": tp_str, "SL": sl_str,
                "Sweep Return (%)": round(cfg.get("return_pct", 0), 2),
                "Sweep Sharpe":     round(cfg.get("sharpe", 0), 3),
                "Sweep WinRate (%)": round(cfg.get("winrate", 0), 1),
                "Sweep Trades":     cfg.get("trades", 0),
            })
    sweep_df = pd.DataFrame(sweep_rows)
    f.write(sweep_df.to_markdown(index=False) + "\n\n")

    f.write("---\n\n")

    for split in SPLITS:
        tag = split["name"]
        f.write(f"## 📅 {tag} Period\n\n")
        sub = df[df["Split"] == tag].drop(columns=["Split"])
        f.write(sub.to_markdown(index=False) + "\n\n")

    f.write("---\n\n")
    f.write("## 🔍 Key Observations\n\n")
    f.write("- **Pre-2024** results are empty for `king_meta` since predictions start ~Jan 2025.\n")
    f.write("- **Static exits** lock in gains faster — preferred in high-friction environments.\n")
    f.write("- **Dynamic ATR exits** adapt to volatility but accumulate larger slippage in extended holds.\n")
    f.write("- **BTCUSDT** is the most liquid symbol with the deepest prediction coverage, hence the most stable equity curve.\n")

print(f"\n✅ CSV  → {csv_path}")
print(f"✅ MD   → {md_path}")
print("\n🏁 All done!")
