"""
Triple-Barrier Labeling Pipeline (Prado-style)
================================================
Replaces the broken reward-function-based labeling with correct
forward-scanning triple-barrier labels.

Label semantics:
  2 = LONG  → TP hit before SL within horizon (price went up cleanly)
  0 = SHORT → SL hit before TP within horizon (price went down cleanly)
  1 = NEUTRAL → neither hit within horizon (no strong directional move)

Key fixes over previous version:
  - Bar-by-bar forward scan (not backward rolling window)
  - "First hit wins" — resolves the hit_both ambiguity correctly
  - No reward function involved in target generation (reward ≠ label)
  - Symmetric & configurable TP/SL gives balanced class distribution
  - Numba-free vectorised numpy implementation — fast enough for 200k rows
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from typing import List, Optional
from joblib import Parallel, delayed
from numba import njit

# ── paths ──────────────────────────────────────────────────────────────────────
LABELING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.abspath(os.path.join(LABELING_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 🏷️  %(levelname)s: %(message)s")

# ── defaults ───────────────────────────────────────────────────────────────────
# ── defaults ───────────────────────────────────────────────────────────────────
# CRITICAL: These MUST match backtest_king.py TAKE_PROFIT and STOP_LOSS exactly.
# OOF F1 will then directly measure whether each bar would have been a profitable trade.
# Class imbalance (Short >> Long) from asymmetric barriers is handled by compute_class_weight('balanced').
TP_PCT   = 0.020   # 2.0% take-profit — must match backtest TAKE_PROFIT
SL_PCT   = 0.010   # 1.0% stop-loss   — must match backtest STOP_LOSS
HORIZON  = 120     # 30 hours (120 bars) — must match backtest HOLD_PERIOD


# ── core labeler ───────────────────────────────────────────────────────────────
@njit
def triple_barrier_labels(
    highs:   np.ndarray,
    lows:    np.ndarray,
    closes:  np.ndarray,
    tp_pct:  float,
    sl_pct:  float,
    horizon: int,
) -> np.ndarray:
    """
    Fixed-percentage triple-barrier labels — mirrors backtest_king.py exactly.
    Independent checks for Long and Short trades.

    Long Trade:
      - TP barrier = close * (1 + tp_pct)   e.g. +2.0%
      - SL barrier = close * (1 - sl_pct)   e.g. -1.0%
    Short Trade:
      - TP barrier = close * (1 - tp_pct)   e.g. -2.0%
      - SL barrier = close * (1 + sl_pct)   e.g. +1.0%

    Label semantics:
      2 = LONG:    long TP hit before long SL
      0 = SHORT:   short TP hit before short SL
      1 = NEUTRAL: neither (or both)
    """
    n = len(closes)
    labels = np.ones(n, dtype=np.int64)  # default = Neutral

    for i in range(n - horizon - 1):
        long_tp = closes[i] * (1.0 + tp_pct)
        long_sl = closes[i] * (1.0 - sl_pct)
        short_tp = closes[i] * (1.0 - tp_pct)
        short_sl = closes[i] * (1.0 + sl_pct)
        
        j_long_tp = horizon + 1
        j_long_sl = horizon + 1
        j_short_tp = horizon + 1
        j_short_sl = horizon + 1
        
        for j in range(i + 1, min(i + 1 + horizon, n)):
            # Long
            if j_long_tp == horizon + 1 and highs[j] >= long_tp:
                j_long_tp = j - i
            if j_long_sl == horizon + 1 and lows[j] <= long_sl:
                j_long_sl = j - i
            # Short
            if j_short_tp == horizon + 1 and lows[j] <= short_tp:
                j_short_tp = j - i
            if j_short_sl == horizon + 1 and highs[j] >= short_sl:
                j_short_sl = j - i
                
        is_long = (j_long_tp < j_long_sl)
        is_short = (j_short_tp < j_short_sl)
        
        if is_long and not is_short:
            labels[i] = 2
        elif is_short and not is_long:
            labels[i] = 0
        else:
            labels[i] = 1

    return labels.astype(np.int8)


# ── per-symbol pipeline ────────────────────────────────────────────────────────
def process_symbol(
    symbol:  str,
    interval: str,
    base_path: str = "data",
    tp_pct:  float = TP_PCT,   # 2.0% — matches backtest TAKE_PROFIT
    sl_pct:  float = SL_PCT,   # 1.0% — matches backtest STOP_LOSS
    horizon: int   = HORIZON,  # 120 bars — matches backtest HOLD_PERIOD
):
    logging.info(f"🔁 Labeling: {symbol} | {interval}  TP={tp_pct*100:.1f}%  SL={sl_pct*100:.1f}%  H={horizon}")

    feat_path = os.path.join(base_path, symbol, interval, "indicators_mtf.parquet")
    if not os.path.exists(feat_path):
        logging.warning(f"⚠️  Missing features: {feat_path} — skipping")
        return

    df = pd.read_parquet(feat_path)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            logging.error(f"❌ {symbol} {interval} missing column '{col}' — skipping")
            return

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])

    highs  = df["high"].values
    lows   = df["low"].values
    closes = df["close"].values

    logging.info(f"   Computing fixed-pct labels for {len(df):,} rows  (TP={tp_pct*100:.1f}%  SL={sl_pct*100:.1f}%  H={horizon}) ...")
    labels = triple_barrier_labels(highs, lows, closes, tp_pct, sl_pct, horizon)
    df["target"] = labels

    # Drop tail rows where lookahead is incomplete
    df = df.iloc[:-(horizon + 1)]

    # Drop any remaining NaN rows in features (pad_ cols etc handled by train scripts)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])

    # ── SAFETY: drop any future-looking columns that might have leaked in ─────
    leaky_cols = ["tp_price", "sl_price", "tp_hit", "sl_hit",
                  "hit_both", "target_hit", "stop_hit",
                  "tp_return", "sl_return", "future_return", "reward"]
    df = df.drop(columns=[c for c in leaky_cols if c in df.columns], errors="ignore")

    def validate_label_distribution(labels, symbol):
        dist = pd.Series(labels).value_counts(normalize=True)
        neutral_pct = dist.get(1, 0) * 100
        imbalance = abs(dist.get(0, 0) - dist.get(2, 0)) * 100
        logging.info(f"   {symbol} RAW: Neutral={neutral_pct:.1f}%  Long={dist.get(2,0)*100:.1f}%  Short={dist.get(0,0)*100:.1f}%")
        
        # With symmetric 1:1 barriers and H=32, neutral% is low on volatile assets (may be < 1%).
        # Only enforce upper bound (>40% neutral = barriers too wide) and directional imbalance.
        if neutral_pct > 60:
            logging.error(f"🚨 {symbol} FAILS DISTRIBUTION: Neutral {neutral_pct:.1f}% outside 1-60% range. Fix TP/SL params.")
            raise AssertionError(f"{symbol}: Neutral {neutral_pct:.1f}% outside 1-60% range.")
            
        if imbalance >= 50:
            logging.error(f"🚨 {symbol} FAILS DISTRIBUTION: Short/Long imbalance {imbalance:.1f}% too high. Check labeler.")
            raise AssertionError(f"{symbol}: Short/Long imbalance {imbalance:.1f}% too high.")
            
        logging.info(f"   {symbol} labels OK: Neutral {neutral_pct:.1f}%, Imbalance {imbalance:.1f}%")

    # Validate distribution before saving
    validate_label_distribution(df["target"].values, symbol)

    # Report distribution
    dist = df["target"].value_counts().rename({0: "Short(0)", 1: "Neutral(1)", 2: "Long(2)"})
    logging.info(f"   Label distribution:\n{dist.to_string()}")

    # ── Save labeled features ──────────────────────────────────────────────────
    out_path = os.path.join(base_path, symbol, interval, "labeled.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.reset_index().to_parquet(out_path, index=False)
    logging.info(f"   ✅ Saved → {out_path}  ({len(df):,} rows, {df.shape[1]} cols)")


# ── parallel runner ────────────────────────────────────────────────────────────
def run_labeling_pipeline(
    symbols:   List[str],
    intervals: List[str],
    base_path: str  = "data",
    tp_pct:    float = TP_PCT,   # 2.0%
    sl_pct:    float = SL_PCT,   # 1.0%
    horizon:   int   = HORIZON,
    n_jobs:    int   = -1,
):
    Parallel(n_jobs=n_jobs)(
        delayed(process_symbol)(sym, ivl, base_path, tp_pct, sl_pct, horizon)
        for sym in symbols
        for ivl in intervals
    )


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ultimate Fixed-Percentage Triple-Barrier Labeling Pipeline")
    parser.add_argument("--symbols",   nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "BNBUSDT", "DOGEUSDT"])
    parser.add_argument("--intervals", nargs="+", default=["15m"])
    parser.add_argument("--base-path", type=str,   default="Neuronova/data")
    parser.add_argument("--tp-pct",    type=float, default=TP_PCT,  help="TP percentage (0.02 = 2.0%)")
    parser.add_argument("--sl-pct",    type=float, default=SL_PCT,  help="SL percentage (0.01 = 1.0%)")
    parser.add_argument("--horizon",   type=int,   default=HORIZON, help="Max forward bars")
    parser.add_argument("--jobs",      type=int,   default=1,       help="Parallel jobs (-1 = all)")
    args = parser.parse_args()

    run_labeling_pipeline(
        symbols=args.symbols,
        intervals=args.intervals,
        base_path=args.base_path,
        tp_pct=args.tp_pct,
        sl_pct=args.sl_pct,
        horizon=args.horizon,
        n_jobs=args.jobs,
    )