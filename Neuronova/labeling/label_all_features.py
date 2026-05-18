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

# ── paths ──────────────────────────────────────────────────────────────────────
LABELING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT  = os.path.abspath(os.path.join(LABELING_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 🏷️  %(levelname)s: %(message)s")

# ── defaults ───────────────────────────────────────────────────────────────────
TP_PCT   = 0.015   # 1.5% take-profit
SL_PCT   = 0.010   # 1.0% stop-loss  (asymmetric → more neutral candles)
HORIZON  = 40      # bars to look forward (~10 hours for 15m)


# ── core labeler ───────────────────────────────────────────────────────────────
def triple_barrier_labels(
    highs:   np.ndarray,
    lows:    np.ndarray,
    closes:  np.ndarray,
    atrs:    np.ndarray,
    tp_mult: float = 1.5,
    sl_mult: float = 1.0,
    horizon: int   = HORIZON,
) -> np.ndarray:
    """
    Compute dynamic triple-barrier labels using ATR-based barriers.
    Returns integer array: 0 (Short), 1 (Neutral), 2 (Long).
    """
    n      = len(closes)
    labels = np.ones(n, dtype=np.int8)  # default = Neutral

    # ATR-based dynamic barriers
    tp_prices = closes + (atrs * tp_mult)
    sl_prices = closes - (atrs * sl_mult)

    for i in range(n - horizon - 1):
        end = min(i + 1 + horizon, n)
        future_highs = highs[i + 1 : end]
        future_lows  = lows[i + 1 : end]

        tp_hit_bars = np.where(future_highs >= tp_prices[i])[0]
        sl_hit_bars = np.where(future_lows  <= sl_prices[i])[0]

        tp_first = tp_hit_bars[0] if len(tp_hit_bars) > 0 else horizon + 1
        sl_first = sl_hit_bars[0] if len(sl_hit_bars) > 0 else horizon + 1

        if tp_first < sl_first:
            labels[i] = 2  # Long — TP hit first
        elif sl_first < tp_first:
            labels[i] = 0  # Short — SL hit first

    labels[n - horizon - 1:] = 1
    return labels


def add_barrier_metadata(
    df:      pd.DataFrame,
    tp_mult: float = 1.5,
    sl_mult: float = 1.0,
    horizon: int   = HORIZON,
) -> pd.DataFrame:
    """Add dynamic metadata columns."""
    df = df.copy()
    if "atr_14" not in df.columns:
        # Fallback to fixed if ATR missing
        df["tp_price"] = df["close"] * (1.0 + 0.015)
        df["sl_price"] = df["close"] * (1.0 - 0.010)
    else:
        df["tp_price"] = df["close"] + (df["atr_14"] * tp_mult)
        df["sl_price"] = df["close"] - (df["atr_14"] * sl_mult)

    future_high = df["high"][::-1].rolling(window=horizon, min_periods=1).max()[::-1].shift(-1)
    future_low  = df["low"][::-1].rolling(window=horizon, min_periods=1).min()[::-1].shift(-1)

    df["tp_hit"]     = future_high >= df["tp_price"]
    df["sl_hit"]     = future_low  <= df["sl_price"]
    df["hit_both"]   = df["tp_hit"] & df["sl_hit"]
    df["target_hit"] = df["tp_hit"] & ~df["sl_hit"]
    df["stop_hit"]   = df["sl_hit"] & ~df["tp_hit"]
    return df


# ── per-symbol pipeline ────────────────────────────────────────────────────────
def process_symbol(
    symbol:  str,
    interval: str,
    base_path: str = "data",
    tp_mult: float = 1.5,
    sl_mult: float = 1.0,
    horizon: int   = HORIZON,
):
    logging.info(f"🔁 Labeling: {symbol} | {interval}  TP_Mult={tp_mult}  SL_Mult={sl_mult}  H={horizon}")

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

    # Ensure ATR exists for dynamic labeling
    if "atr_14" not in df.columns:
        logging.warning(f"⚠️  'atr_14' missing for {symbol}-{interval}. Using fixed barriers.")
        df["atr_for_labels"] = df["close"] * 0.01  # 1% fallback
    else:
        df["atr_for_labels"] = df["atr_14"]

    highs  = df["high"].values
    lows   = df["low"].values
    closes = df["close"].values
    atrs   = df["atr_for_labels"].values

    logging.info(f"   Computing ultimate dynamic labels for {len(df):,} rows ...")
    labels = triple_barrier_labels(highs, lows, closes, atrs, tp_mult, sl_mult, horizon)
    df["target"] = labels

    df_barrier = add_barrier_metadata(df[["open","high","low","close","atr_14","target"]].copy() if "atr_14" in df.columns else df[["open","high","low","close","target"]].copy(), tp_mult, sl_mult, horizon)

    # Drop tail rows where lookahead is incomplete
    df = df.iloc[:-(horizon + 1)]
    df_barrier = df_barrier.iloc[:-(horizon + 1)]

    # Drop any remaining NaN rows in features (pad_ cols etc handled by train scripts)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])

    # ── SAFETY: drop any future-looking columns that might have leaked in ─────
    leaky_cols = ["tp_price", "sl_price", "tp_hit", "sl_hit",
                  "hit_both", "target_hit", "stop_hit",
                  "tp_return", "sl_return", "future_return", "reward"]
    df = df.drop(columns=[c for c in leaky_cols if c in df.columns], errors="ignore")

    # Report distribution
    dist = df["target"].value_counts().rename({0: "Short(0)", 1: "Neutral(1)", 2: "Long(2)"})
    logging.info(f"   Label distribution:\n{dist.to_string()}")
    long_pct = (df["target"] == 2).mean() * 100
    if long_pct < 5.0:
        logging.warning(f"   ⚠️  Long class only {long_pct:.1f}% — consider widening TP or horizon")

    # ── Save labeled features (NO barrier metadata — leakage-proof) ───────────
    out_path = os.path.join(base_path, symbol, interval, "labeled.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.reset_index().to_parquet(out_path, index=False)
    logging.info(f"   ✅ Saved → {out_path}  ({len(df):,} rows, {df.shape[1]} cols)")

    # Save barrier metadata separately (for TP/SL analysis only)
    barrier_path = os.path.join(base_path, symbol, interval, "tp_sl_barrier.parquet")
    df_barrier.reset_index().to_parquet(barrier_path, index=False)
    logging.info(f"   ✅ Barrier metadata → {barrier_path}")


# ── parallel runner ────────────────────────────────────────────────────────────
def run_labeling_pipeline(
    symbols:   List[str],
    intervals: List[str],
    base_path: str  = "data",
    tp_mult:   float = 1.5,
    sl_mult:   float = 1.0,
    horizon:   int   = HORIZON,
    n_jobs:    int   = -1,
):
    Parallel(n_jobs=n_jobs)(
        delayed(process_symbol)(sym, ivl, base_path, tp_mult, sl_mult, horizon)
        for sym in symbols
        for ivl in intervals
    )


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ultimate ATR-Based Triple-Barrier Labeling Pipeline")
    parser.add_argument("--symbols",   nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--intervals", nargs="+", default=["15m"])
    parser.add_argument("--base-path", type=str,   default="data")
    parser.add_argument("--tp-mult",   type=float, default=1.5,  help="TP ATR multiplier")
    parser.add_argument("--sl-mult",   type=float, default=1.0,  help="SL ATR multiplier")
    parser.add_argument("--horizon",   type=int,   default=HORIZON, help="Max forward bars")
    parser.add_argument("--jobs",      type=int,   default=1,       help="Parallel jobs (-1 = all)")
    args = parser.parse_args()

    run_labeling_pipeline(
        symbols=args.symbols,
        intervals=args.intervals,
        base_path=args.base_path,
        tp_mult=args.tp_mult,
        sl_mult=args.sl_mult,
        horizon=args.horizon,
        n_jobs=args.jobs,
    )