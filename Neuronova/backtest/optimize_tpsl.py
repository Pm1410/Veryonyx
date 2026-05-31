"""
TP/SL ATR Multiplier Optimizer for Neuronova
=============================================
Grid-searches across all regime-specific (SL_mult, TP_mult) combinations
using the real Meta-King predictions on the held-out 10% backtest slice.

Outputs:
  - Per-regime best config (Profit Factor, Win Rate, CAGR)
  - Cross-regime optimal config table (saved to CSV)
  - Top 10 configs overall ranked by Profit Factor
  - Recommended ATR_MULTIPLIERS dict to paste into backtest_trailing_manager.py

Usage:
  python -m Neuronova.backtest.optimize_tpsl --symbol BTCUSDT --interval 15m
"""

import os
import sys
import time
import argparse
import itertools
import warnings
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(os.path.join(PROJECT_ROOT, "Neuronova"))

from Neuronova.models.train_meta_model import load_and_merge_data

# ── Constants ────────────────────────────────────────────────────────────────
FEE_PER_SIDE = 0.0002       # 0.02% Bybit maker fee (Limit orders)
REGIME_THRESHOLDS = {0: 0.72, 1: 0.65, 2: 0.72}
INITIAL_CAPITAL   = 10_000.0
MIN_KELLY         = 0.05
MIN_RR            = 2.0

# ── Symbol-specific overrides ─────────────────────────────────────────────────
# SOLUSDT has lower Meta-King confidence (mean 0.57, max 0.84 vs BTC/ETH >0.90)
# Raising threshold and min R:R to only enter when the model is highly certain
SYMBOL_THRESHOLD_OVERRIDES = {
    "SOLUSDT": {0: 0.72, 1: 0.72, 2: 0.72},  # All regimes require 72%+ confidence
}
SYMBOL_MIN_RR_OVERRIDES = {
    "SOLUSDT": 2.5,   # Require better R:R to compensate for lower signal quality
}

# ── Grid to search ───────────────────────────────────────────────────────────
SL_MULTS = [0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
TP_MULTS = [1.8, 2.0, 2.5, 2.8, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]

TRAIL_ACTIVATIONS = [0.40, 0.50, 0.60]   # % of TP to activate trailing
TRAIL_FLOORS      = [0.30, 0.40, 0.50]   # % of peak PnL to trail at

# ── Helpers ──────────────────────────────────────────────────────────────────
def kelly_size(conf, rr, capital):
    if rr <= 0:
        return capital * MIN_KELLY
    p = conf
    q = 1 - p
    k = (p * rr - q) / rr
    return capital * min(max(k, MIN_KELLY), MAX_KELLY)


def run_backtest_with_params(
    candles,           # numpy array: [price, atr, regime, prob_up, prob_neutral, prob_down, close_1h, ema_50_1h]
    trail_activation=0.50,
    trail_floor=0.40,
    regime_sl_mults=None,
    regime_tp_mults=None,
    symbol="BTCUSDT",  # used for symbol-specific threshold overrides
):
    """
    Fast numpy-native backtest (no pandas row iteration).
    candles columns: [price, atr, regime, prob_up, prob_neutral, prob_down, close_1h, ema_50_1h]
    """
    if regime_sl_mults is None:
        regime_sl_mults = {0: 1.2, 1: 1.5, 2: 2.0}
    if regime_tp_mults is None:
        regime_tp_mults = {0: 2.8, 1: 3.5, 2: 4.5}

    # Symbol-specific overrides
    thresholds = SYMBOL_THRESHOLD_OVERRIDES.get(symbol, REGIME_THRESHOLDS)
    min_rr     = SYMBOL_MIN_RR_OVERRIDES.get(symbol, MIN_RR)

    capital    = INITIAL_CAPITAL
    position   = None
    peak_pnl   = 0.0
    trailing   = False
    trades     = []
    hours_max  = 32

    for i in range(len(candles)):
        price    = candles[i, 0]
        atr      = candles[i, 1]
        regime   = int(candles[i, 2])
        prob_up  = candles[i, 3]
        prob_dn  = candles[i, 5]

        confidence = max(prob_up, prob_dn)
        direction  = 1 if prob_up > prob_dn else -1
        threshold  = thresholds.get(regime, 0.65)

        sl_mult = regime_sl_mults[regime]
        tp_mult = regime_tp_mults[regime]
        tp_pct  = (atr * tp_mult) / price
        sl_pct  = (atr * sl_mult) / price

        eff_tp = tp_pct - FEE_PER_SIDE * 2
        eff_sl = sl_pct + FEE_PER_SIDE * 2
        rr     = eff_tp / eff_sl if eff_sl > 0 else 0

        close_1h = candles[i, 6]
        ema_1h   = candles[i, 7]
        close_4h = candles[i, 8]
        ema_4h   = candles[i, 9]

        # ── Exit check ──────────────────────────────────────────────────────
        if position is not None:
            pnl_pct = ((price - position[0]) / position[0]) * position[1]   # [0]=entry, [1]=dir

            if pnl_pct > peak_pnl:
                peak_pnl = pnl_pct

            p_tp = position[2]
            p_sl = position[3]

            # ── Strategy 2: Partial Profit Lock ─────────────────────────────
            # When price hits 50% of TP and we haven't locked yet:
            #   • Bank half the position at current PnL
            #   • Move SL to breakeven (only costs are fees)
            #   • Remaining half rides to full TP with no downside
            if position[7] == 0 and pnl_pct >= p_tp * 0.50:
                partial_gross = pnl_pct - FEE_PER_SIDE * 2
                half_kelly    = position[4] * 0.5
                capital      *= (1 + partial_gross * half_kelly)
                trades.append((partial_gross, capital))
                position[4]  *= 0.5                    # remaining half of position
                position[3]   = FEE_PER_SIDE * 2       # SL moves to breakeven (entry + fees)
                position[7]   = 1                      # mark partial exit taken
                trailing      = False                   # reset trailing for clean ride

            exit_reason = None

            if pnl_pct >= p_tp:
                exit_reason = "tp"
            elif pnl_pct <= -p_sl:
                exit_reason = "sl"
            else:
                if peak_pnl >= p_tp * trail_activation:
                    trailing = True
                if trailing and pnl_pct < peak_pnl * trail_floor:
                    exit_reason = "trail"
                elif regime != position[5] and pnl_pct > 0:
                    exit_reason = "regime_flip"
                elif position[6] > hours_max and abs(pnl_pct) < p_sl * 0.3:
                    exit_reason = "time_stop"

            if exit_reason:
                gross_pnl = pnl_pct - FEE_PER_SIDE * 2
                capital   *= (1 + gross_pnl * position[4])   # [4]=kelly_frac (remaining)
                trades.append((gross_pnl, capital))
                position  = None
                peak_pnl  = 0.0
                trailing  = False

        # ── Entry check ─────────────────────────────────────────────────────
        # Signal Stacking (HTF Trend filter): only enter long if close_1h > ema_1h, short if close_1h < ema_1h
        trend_aligned_1h = (direction == 1 and close_1h > ema_1h) or (direction == -1 and close_1h < ema_1h)
        # 4h alignment check for Dynamic TP Extension
        trend_aligned_4h = (direction == 1 and close_4h > ema_4h) or (direction == -1 and close_4h < ema_4h)

        if position is None and confidence >= threshold and rr >= min_rr and trend_aligned_1h:
            p  = confidence
            q  = 1 - p
            k  = (p * rr - q) / rr
            # Regime-conditional Kelly Cap: Bearish/Bullish get 0.25, Neutral gets 0.20
            max_kelly_val = 0.25 if regime in (0, 2) else 0.20
            kf = min(max(k, MIN_KELLY), max_kelly_val)

            # ── Strategy 1: Dynamic TP Extension ─────────────────────────────
            # When ALL THREE timeframes align (15m signal + 1h + 4h trend),
            # extend TP by 1.4× to capture the full trending move.
            # SL remains unchanged — zero additional risk.
            entry_tp = tp_pct * 1.4 if trend_aligned_4h else tp_pct

            # position: [entry_price, direction, tp_pct, sl_pct, kelly_frac, regime, hours, partial_taken]
            position = [price, direction, entry_tp, sl_pct, kf, regime, 0.0, 0]

        if position is not None:
            position[6] += 0.25

    return trades, capital


def compute_metrics(trades, final_capital):
    """Compute aggregate performance metrics from list of (pnl, capital) tuples."""
    if not trades:
        return {
            "n_trades":      0,
            "win_rate":      0.0,
            "profit_factor": 0.0,
            "total_return":  0.0,
            "max_drawdown":  0.0,
            "avg_pnl":       0.0,
            "avg_winner":    0.0,
            "avg_loser":     0.0,
            "sharpe":        0.0,
        }

    pnl_arr = np.array([t[0] for t in trades])
    cap_arr = np.array([t[1] for t in trades])

    winners = pnl_arr[pnl_arr > 0]
    losers  = pnl_arr[pnl_arr < 0]

    gross_profit = winners.sum() if len(winners) else 0.0
    gross_loss   = abs(losers.sum()) if len(losers) else 1e-9

    rolling_max = np.maximum.accumulate(cap_arr)
    drawdowns   = (cap_arr - rolling_max) / rolling_max
    max_dd      = drawdowns.min()

    sharpe = (pnl_arr.mean() / (pnl_arr.std() + 1e-9)) * np.sqrt(252 * 4)

    return {
        "n_trades":      len(pnl_arr),
        "win_rate":      float((pnl_arr > 0).mean()),
        "profit_factor": float(gross_profit / gross_loss),
        "total_return":  float((final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL),
        "max_drawdown":  float(max_dd),
        "avg_pnl":       float(pnl_arr.mean()),
        "avg_winner":    float(winners.mean()) if len(winners) else 0.0,
        "avg_loser":     float(losers.mean()) if len(losers) else 0.0,
        "sharpe":        float(sharpe),
    }


def optimize(symbol="BTCUSDT", interval="15m"):
    print(f"\n{'='*60}")
    print(f"  TP/SL Optimizer | {symbol} {interval}")
    print(f"{'='*60}\n")

    # ── 1. Load data ─────────────────────────────────────────────────────────
    print("📦 Loading data...")
    X, y, timestamps = load_and_merge_data(symbol, interval)

    # ── 2. Load all King folds & avg probabilities ───────────────────────────
    print("🤖 Loading Meta-King folds...")
    king_base = os.path.join(
        PROJECT_ROOT,
        f"Neuronova/models/trained/Assets/{symbol}/{interval}/Meta King/meta_king"
    )
    fold_models = []
    for fold in range(4):
        path = os.path.join(king_base, f"king_fold_{fold}.pkl")
        if os.path.exists(path):
            fold_models.append(joblib.load(path))
    
    if not fold_models:
        print("❌ No King fold models found. Aborting.")
        return

    print(f"   Loaded {len(fold_models)} King fold(s).")

    # Held-out 10% slice
    backtest_start = int(len(X) * 0.90)
    X_bt           = X.iloc[backtest_start:].reset_index(drop=True)
    ts_bt          = list(timestamps[backtest_start:])

    print(f"   Backtest window: {len(X_bt)} candles ({ts_bt[0]} → {ts_bt[-1]})")

    # Average probabilities across all folds
    print("⚙️  Running ensemble inference...")
    # Filter columns to only what models expect (in case new OOF files are in folder)
    expected_cols = fold_models[0].feature_names_in_ if hasattr(fold_models[0], "feature_names_in_") else X_bt.columns
    X_bt_filtered = X_bt[expected_cols]
    all_probs = np.stack([m.predict_proba(X_bt_filtered) for m in fold_models], axis=0)
    probs_avg = all_probs.mean(axis=0)   # shape: (n_candles, 3)

    # Build numpy candles array: [price, atr, regime, prob_up, prob_neutral, prob_down]
    # This avoids re-indexing pandas during the tight backtest loop
    print("🔧 Building candles numpy array for fast backtesting...")
    atr_col    = "atr_14_15m" if "atr_14_15m" in X_bt.columns else ("current_atr" if "current_atr" in X_bt.columns else None)
    regime_col = "latent_regime" if "latent_regime" in X_bt.columns else None

    prices  = X_bt["close"].values.astype(np.float64) if "close" in X_bt.columns else np.ones(len(X_bt))
    atrs    = X_bt[atr_col].values.astype(np.float64) if atr_col else prices * 0.01
    regimes = X_bt[regime_col].fillna(1).values.astype(np.float64) if regime_col else np.ones(len(X_bt))

    close_1h_vals  = X_bt["close_1h"].values.astype(np.float64)  if "close_1h"  in X_bt.columns else prices
    ema_50_1h_vals = X_bt["ema_50_1h"].values.astype(np.float64) if "ema_50_1h" in X_bt.columns else prices
    close_4h_vals  = X_bt["close_4h"].values.astype(np.float64)  if "close_4h"  in X_bt.columns else prices
    ema_50_4h_vals = X_bt["ema_50_4h"].values.astype(np.float64) if "ema_50_4h" in X_bt.columns else prices

    candles_np = np.stack([
        prices,
        atrs,
        regimes,
        probs_avg[:, 2],   # prob_up
        probs_avg[:, 1],   # prob_neutral
        probs_avg[:, 0],   # prob_down
        close_1h_vals,
        ema_50_1h_vals,
        close_4h_vals,
        ema_50_4h_vals,
    ], axis=1)  # shape: (n_candles, 10)
    print(f"   Candles array ready (with 1h+4h trend features): {candles_np.shape}")

    # ── 3. Per-regime single-regime sweep ────────────────────────────────────
    print("\n🔍 Phase 1: Per-regime sweep (fixing other regimes to defaults)...\n")
    DEFAULT_SL = {0: 1.2, 1: 1.5, 2: 2.0}
    DEFAULT_TP = {0: 2.8, 1: 3.5, 2: 4.5}

    per_regime_best = {}
    for target_regime in [0, 1, 2]:
        regime_label = {0: "Bearish 🐻", 1: "Neutral ⚡", 2: "Bullish 🐮"}[target_regime]
        print(f"  Regime {target_regime} ({regime_label})")
        
        best_pf     = -999
        best_config = None
        results     = []

        for sl_m, tp_m in itertools.product(SL_MULTS, TP_MULTS):
            rr_theoretical = (tp_m - FEE_PER_SIDE * 2) / (sl_m + FEE_PER_SIDE * 2)
            if rr_theoretical < MIN_RR:
                continue   # Skip configs that mathematically can't clear R:R gate

            sl_mults = dict(DEFAULT_SL)
            tp_mults = dict(DEFAULT_TP)
            sl_mults[target_regime] = sl_m
            tp_mults[target_regime] = tp_m

            trades, final_cap = run_backtest_with_params(
                candles_np,
                regime_sl_mults=sl_mults,
                regime_tp_mults=tp_mults,
                symbol=symbol,
            )
            metrics = compute_metrics(trades, final_cap)

            if metrics["n_trades"] >= 5:  # Minimum trades for statistical validity
                results.append({
                    "regime":        target_regime,
                    "sl_mult":       sl_m,
                    "tp_mult":       tp_m,
                    "rr_theor":      round(tp_m / sl_m, 2),
                    **metrics,
                })

                # Composite score: PF weighted by trade count, penalise drawdown
                score = metrics["profit_factor"] * np.log1p(metrics["n_trades"]) * (1 + metrics["max_drawdown"])
                if metrics["profit_factor"] > best_pf and metrics["n_trades"] >= 5:
                    best_pf     = metrics["profit_factor"]
                    best_config = (sl_m, tp_m)

        if best_config:
            per_regime_best[target_regime] = best_config
            print(f"    ✅ Best → SL={best_config[0]}×ATR  TP={best_config[1]}×ATR  PF={best_pf:.2f}")
        else:
            per_regime_best[target_regime] = (DEFAULT_SL[target_regime], DEFAULT_TP[target_regime])
            print(f"    ⚠️  Insufficient trades — keeping defaults")

    # ── 4. Joint sweep using per-regime best as anchors ──────────────────────
    print("\n🔍 Phase 2: Joint cross-regime sweep (neighbourhood search around best-per-regime)...\n")

    def expand(val, candidates):
        """Return val ± neighbours from candidates."""
        idx = candidates.index(val) if val in candidates else 0
        lo  = max(0, idx - 1)
        hi  = min(len(candidates) - 1, idx + 2)
        return candidates[lo:hi+1]

    joint_results = []
    best_joint_pf = -999
    best_joint    = None

    r0_sl_search = expand(per_regime_best[0][0], SL_MULTS)
    r0_tp_search = expand(per_regime_best[0][1], TP_MULTS)
    r1_sl_search = expand(per_regime_best[1][0], SL_MULTS)
    r1_tp_search = expand(per_regime_best[1][1], TP_MULTS)
    r2_sl_search = expand(per_regime_best[2][0], SL_MULTS)
    r2_tp_search = expand(per_regime_best[2][1], TP_MULTS)

    total_combos = (
        len(r0_sl_search) * len(r0_tp_search) *
        len(r1_sl_search) * len(r1_tp_search) *
        len(r2_sl_search) * len(r2_tp_search)
    )
    print(f"  Evaluating {total_combos} joint configurations...")

    done = 0
    t0   = time.time()
    for r0_sl, r0_tp, r1_sl, r1_tp, r2_sl, r2_tp in itertools.product(
        r0_sl_search, r0_tp_search,
        r1_sl_search, r1_tp_search,
        r2_sl_search, r2_tp_search,
    ):
        sl_mults = {0: r0_sl, 1: r1_sl, 2: r2_sl}
        tp_mults = {0: r0_tp, 1: r1_tp, 2: r2_tp}

        trades, final_cap = run_backtest_with_params(
            candles_np,
            regime_sl_mults=sl_mults,
            regime_tp_mults=tp_mults,
            symbol=symbol,
        )
        metrics = compute_metrics(trades, final_cap)
        done += 1

        if done % max(1, total_combos // 20) == 0:
            elapsed = time.time() - t0
            eta     = (elapsed / done) * (total_combos - done)
            print(f"  [{done}/{total_combos}]  elapsed={elapsed:.1f}s  ETA={eta:.0f}s")

        if metrics["n_trades"] < 5:
            continue

        joint_results.append({
            "r0_sl": r0_sl, "r0_tp": r0_tp,
            "r1_sl": r1_sl, "r1_tp": r1_tp,
            "r2_sl": r2_sl, "r2_tp": r2_tp,
            **metrics,
        })

        if metrics["profit_factor"] > best_joint_pf:
            best_joint_pf = metrics["profit_factor"]
            best_joint    = (r0_sl, r0_tp, r1_sl, r1_tp, r2_sl, r2_tp)

    # ── 5. Trailing stop sweep on best joint config ──────────────────────────
    print("\n🔍 Phase 3: Trailing stop sweep on best joint config...\n")
    trail_results = []
    if best_joint:
        r0_sl, r0_tp, r1_sl, r1_tp, r2_sl, r2_tp = best_joint
        sl_mults = {0: r0_sl, 1: r1_sl, 2: r2_sl}
        tp_mults = {0: r0_tp, 1: r1_tp, 2: r2_tp}

        for ta, tf in itertools.product(TRAIL_ACTIVATIONS, TRAIL_FLOORS):
            if tf >= ta:
                continue  # floor must be < activation fraction to make sense
            trades, final_cap = run_backtest_with_params(
                candles_np,
                trail_activation=ta,
                trail_floor=tf,
                regime_sl_mults=sl_mults,
                regime_tp_mults=tp_mults,
                symbol=symbol,
            )
            metrics = compute_metrics(trades, final_cap)
            if metrics["n_trades"] >= 5:
                trail_results.append({
                    "trail_activation": ta,
                    "trail_floor":      tf,
                    **metrics
                })

    # ── 6. Results ────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  RESULTS")
    print("="*60)

    # Per-regime summary
    print("\n📊 Per-Regime Best Configs:")
    for r, (sl, tp) in per_regime_best.items():
        label = {0: "Bearish 🐻", 1: "Neutral ⚡", 2: "Bullish 🐮"}[r]
        print(f"  Regime {r} ({label}): SL={sl}×ATR  TP={tp}×ATR  (theoretical R:R={tp/sl:.2f})")

    # Top-10 joint configs
    if joint_results:
        df_joint = pd.DataFrame(joint_results).sort_values("profit_factor", ascending=False).reset_index(drop=True)
        print(f"\n🏆 Top 10 Joint Configs (by Profit Factor):\n")
        print(df_joint.head(10).to_string(index=True))

        # Save to CSV
        out_dir = os.path.join(PROJECT_ROOT, "Neuronova", "data", "reporting")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"tpsl_optimization_{symbol}_{interval}.csv")
        df_joint.to_csv(out_path, index=False)
        print(f"\n💾 Full results saved → {out_path}")

    # Best trailing config
    best_trail_row = None
    if trail_results:
        df_trail = pd.DataFrame(trail_results).sort_values("profit_factor", ascending=False).reset_index(drop=True)
        best_trail_row = df_trail.iloc[0]
        print(f"\n📈 Best Trailing Stop Config:")
        print(f"   Activation: {best_trail_row['trail_activation']*100:.0f}% of TP")
        print(f"   Floor:      {best_trail_row['trail_floor']*100:.0f}% of peak PnL")
        print(f"   PF={best_trail_row['profit_factor']:.2f}  Win%={best_trail_row['win_rate']:.1%}  MaxDD={best_trail_row['max_drawdown']:.1%}")

    # ── 7. Final recommendation & save JSON config ────────────────────────────
    print("\n" + "="*60)
    print("  💡 RECOMMENDED CONFIG")
    print("="*60)

    if best_joint:
        r0_sl, r0_tp, r1_sl, r1_tp, r2_sl, r2_tp = best_joint

        # Run one last time with best config to print full metrics
        sl_mults = {0: r0_sl, 1: r1_sl, 2: r2_sl}
        tp_mults = {0: r0_tp, 1: r1_tp, 2: r2_tp}
        trades, final_cap = run_backtest_with_params(
            candles_np,
            regime_sl_mults=sl_mults,
            regime_tp_mults=tp_mults,
            symbol=symbol,
        )
        m = compute_metrics(trades, final_cap)

        trail_activation = float(best_trail_row["trail_activation"]) if best_trail_row is not None else 0.60
        trail_floor      = float(best_trail_row["trail_floor"])      if best_trail_row is not None else 0.30

        print(f"""
  ATR_MULTIPLIERS = {{
      #          SL        TP
      0: ({r0_sl},  {r0_tp}),   # Bearish 🐻
      1: ({r1_sl},  {r1_tp}),   # Neutral  ⚡
      2: ({r2_sl},  {r2_tp}),   # Bullish  🐮
  }}

  ── Backtest Performance ──────────────────────────────
  Trades:        {m['n_trades']}
  Win Rate:      {m['win_rate']:.1%}
  Profit Factor: {m['profit_factor']:.3f}
  Total Return:  {m['total_return']:.1%}
  Max Drawdown:  {m['max_drawdown']:.1%}
  Sharpe:        {m['sharpe']:.2f}
  Avg Winner:    {m['avg_winner']:.3%}
  Avg Loser:     {m['avg_loser']:.3%}

  TrailingExitManager:
    trail_activation = {trail_activation}   (activate after {trail_activation*100:.0f}% of TP hit)
    trail_floor      = {trail_floor}        (trail at {trail_floor*100:.0f}% of peak PnL)
""")

        # ── Save machine-readable JSON config ─────────────────────────────────
        import json
        config = {
            "symbol":   symbol,
            "interval": interval,
            "optimized_at": datetime.utcnow().isoformat() + "Z",
            "backtest_window_candles": len(candles_np),
            "performance": {
                "n_trades":      m["n_trades"],
                "win_rate":      round(m["win_rate"],    4),
                "profit_factor": round(m["profit_factor"], 4),
                "total_return":  round(m["total_return"],  4),
                "max_drawdown":  round(m["max_drawdown"],  4),
                "sharpe":        round(m["sharpe"],        4),
                "avg_winner":    round(m["avg_winner"],    6),
                "avg_loser":     round(m["avg_loser"],     6),
            },
            "atr_multipliers": {
                "bearish": {"sl": r0_sl, "tp": r0_tp},   # regime 0
                "neutral": {"sl": r1_sl, "tp": r1_tp},   # regime 1
                "bullish": {"sl": r2_sl, "tp": r2_tp},   # regime 2
            },
            "trailing": {
                "activation_fraction": trail_activation,
                "floor_fraction":      trail_floor,
            }
        }

        cfg_dir  = os.path.join(PROJECT_ROOT, "Neuronova", "config", "tpsl_configs")
        os.makedirs(cfg_dir, exist_ok=True)
        cfg_path = os.path.join(cfg_dir, f"{symbol}_{interval}.json")
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=4)
        print(f"  ✅ Per-symbol config saved → {cfg_path}")

    print("="*60)
    print(f"\n✅ Optimization complete for {symbol}.")
    return best_joint, best_trail_row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TP/SL ATR Multiplier Optimizer")
    parser.add_argument("--symbols",  nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--interval", type=str,  default="15m")
    args = parser.parse_args()

    for sym in args.symbols:
        print(f"\n{'#'*60}")
        print(f"# Starting optimization for {sym}")
        print(f"{'#'*60}")
        optimize(symbol=sym, interval=args.interval)

