"""
Weekly KPI Report — paper trading vs backtest comparison.

Loads all trade CSV files from Neuronova/logs/paper_trades/ and computes
live performance metrics against backtest baselines. Prints a go/no-go
decision recommendation based on 4-week observation targets.

Usage:
    python Neuronova/reporting/weekly_kpi_report.py --weeks 1
    python Neuronova/reporting/weekly_kpi_report.py --weeks 2 --symbol BTCUSDT
    python Neuronova/reporting/weekly_kpi_report.py --weeks 4 --by-regime
"""

import argparse
import glob
import os
import sys
from typing import Optional

import pandas as pd

# ── Backtest Baselines (Phase 10 / 11 results) ─────────────────────────────────
BACKTEST_PF        = 1.22   # Target profit factor from backtest
BACKTEST_WIN_RATE  = 0.51   # Target win rate from backtest
BACKTEST_RR        = 1.17   # Target R:R ratio from backtest

# ── Pause/Degradation Thresholds ───────────────────────────────────────────────
PAUSE_PF           = 0.90   # Live PF below this → something is structurally broken
PAUSE_WIN_RATE     = 0.42   # Live win rate below this → model has degraded
PAUSE_RR           = 0.90   # Live R:R below this → TP/SL are wrong in live conditions

# ── Go-Live Decision Gates ─────────────────────────────────────────────────────
GOLIVE_PF          = 1.10   # PF above this after 4 weeks → go live at 20% capital
WATCHMORE_PF_LOW   = 0.95   # PF between 0.95-1.10 → paper trade 2 more weeks

LOG_DIR = os.path.join("Neuronova", "logs", "paper_trades")


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_trades(symbol: Optional[str] = None) -> pd.DataFrame:
    """
    Load all trade CSVs from the paper_trades directory.

    Args:
        symbol: If provided, load only files for this symbol. E.g. "BTCUSDT"

    Returns:
        Concatenated DataFrame of all trades, or empty DataFrame if none found.
    """
    if not os.path.exists(LOG_DIR):
        print(f"⚠️  Log directory not found: {LOG_DIR}")
        return pd.DataFrame()

    if symbol:
        pattern = os.path.join(LOG_DIR, f"{symbol}_*.csv")
    else:
        pattern = os.path.join(LOG_DIR, "*.csv")

    files = glob.glob(pattern)
    if not files:
        print(f"⚠️  No trade files found in {LOG_DIR} (pattern: {pattern})")
        return pd.DataFrame()

    dfs = []
    for f in sorted(files):
        try:
            df_part = pd.read_csv(f)
            if not df_part.empty:
                dfs.append(df_part)
        except Exception as e:
            print(f"⚠️  Could not load {f}: {e}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)
    df["pnl_pct"] = pd.to_numeric(df["pnl_pct"], errors="coerce").fillna(0.0)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    return df


# ── KPI Computation ────────────────────────────────────────────────────────────

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Compute core trading KPIs from a trade DataFrame.

    Returns a dict with all metrics needed for print_report().
    """
    if df.empty:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "rr_achieved": 0.0,
            "avg_winner": 0.0,
            "avg_loser": 0.0,
            "time_stop_pct": 0.0,
            "tp_pct": 0.0,
            "sl_pct": 0.0,
            "trailing_stop_pct": 0.0,
            "signal_flip_pct": 0.0,
        }

    pnl = df["pnl_pct"]
    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]

    gross_profit = winners.sum()
    gross_loss = abs(losers.sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    avg_winner = winners.mean() if not winners.empty else 0.0
    avg_loser = losers.mean() if not losers.empty else 0.0
    rr_achieved = abs(avg_winner / avg_loser) if avg_loser != 0 else float("inf")

    n = len(df)

    def _exit_pct(pattern: str) -> float:
        if "exit_reason" not in df.columns:
            return 0.0
        mask = df["exit_reason"].str.contains(pattern, case=False, na=False)
        return len(df[mask]) / n if n > 0 else 0.0

    return {
        "trade_count": n,
        "win_rate": (pnl > 0).mean(),
        "profit_factor": profit_factor,
        "rr_achieved": rr_achieved,
        "avg_winner": avg_winner,
        "avg_loser": avg_loser,
        "time_stop_pct": _exit_pct("time_stop"),
        "tp_pct": _exit_pct("take_profit|tp"),
        "sl_pct": _exit_pct("stop_loss|sl"),
        "trailing_stop_pct": _exit_pct("trailing"),
        "signal_flip_pct": _exit_pct("signal_flip|regime_flip"),
    }


# ── Report Printing ────────────────────────────────────────────────────────────

def _status(live: float, threshold: float, higher_is_better: bool = True) -> str:
    ok = live >= threshold if higher_is_better else live <= threshold
    return "✅ OK" if ok else "🚨 BROKEN"


def print_report(kpis: dict, weeks_elapsed: int = 1) -> None:
    """Print the weekly performance report with go/no-go decision gate."""
    n = kpis["trade_count"]
    pf = kpis["profit_factor"]
    wr = kpis["win_rate"]
    rr = kpis["rr_achieved"]
    avg_w = kpis["avg_winner"]
    avg_l = kpis["avg_loser"]

    pf_status = _status(pf, PAUSE_PF)
    wr_status = _status(wr, PAUSE_WIN_RATE)
    rr_status = _status(rr, PAUSE_RR)

    print()
    print("═" * 56)
    print(f"  NEURONOVA PAPER TRADING — WEEK {weeks_elapsed} REPORT")
    print("═" * 56)
    print()
    print(f"  Trades this period: {n}")
    if n == 0:
        print("  No trades found. Start the paper trader first.")
        print("═" * 56)
        return

    pf_str  = f"{pf:.2f}" if pf != float("inf") else "∞"
    rr_str  = f"{rr:.2f}" if rr != float("inf") else "∞"

    print()
    print(f"  {'KPI':<18} {'Live':<10} {'Backtest':<10} Status")
    print(f"  {'─'*52}")
    print(f"  {'Profit Factor':<18} {pf_str:<10} {'1.22':<10} {pf_status}")
    print(f"  {'Win Rate':<18} {wr:.1%}     {'51.0%':<10} {wr_status}")
    print(f"  {'R:R Achieved':<18} {rr_str:<10} {'1.17':<10} {rr_status}")
    print()
    print(f"  Avg Winner:  {avg_w:.3%}")
    print(f"  Avg Loser:  {avg_l:.3%}")
    print()
    print(f"  Exit Reason Breakdown:")
    print(f"    take_profit  : {kpis['tp_pct']:.1%}  (backtest target ~23%)")
    print(f"    stop_loss    : {kpis['sl_pct']:.1%}  (backtest target ~25%)")
    print(f"    trailing_stop: {kpis['trailing_stop_pct']:.1%}  (backtest target ~11%)")
    print(f"    time_stop    : {kpis['time_stop_pct']:.1%}  (backtest target ~16%)")
    print(f"    signal_flip  : {kpis['signal_flip_pct']:.1%}")

    print()
    print("═" * 56)
    print("  DECISION GATE")
    print("═" * 56)
    print()

    # Hard stop check first
    if pf < PAUSE_PF or wr < PAUSE_WIN_RATE or rr < PAUSE_RR:
        print("  🔴 HARD STOP — One or more KPIs below pause threshold:")
        if pf < PAUSE_PF:
            print(f"     PF {pf_str} < {PAUSE_PF} → structural issue or execution problem")
        if wr < PAUSE_WIN_RATE:
            print(f"     Win Rate {wr:.1%} < {PAUSE_WIN_RATE:.1%} → model may have degraded")
        if rr < PAUSE_RR:
            print(f"     R:R {rr_str} < {PAUSE_RR} → TP/SL targets are wrong in live")
        print()
        print("  Action: Stop paper trading. Investigate root cause before continuing.")

    elif weeks_elapsed < 4:
        remaining = 4 - weeks_elapsed
        print(f"  🟡 CONTINUE — Week {weeks_elapsed}/4 of observation period.")
        print(f"     {remaining} week(s) remaining before go/no-go decision.")
        print(f"     PF={pf_str} is {'on track' if pf >= BACKTEST_PF * 0.9 else 'tracking below target'}.")

    elif pf >= GOLIVE_PF:
        print(f"  🟢 GO LIVE — PF={pf_str} ≥ {GOLIVE_PF}")
        print("     → Deploy live capital at 20% of intended position sizing.")
        print("     → Run 2 more weeks at 20% before scaling to full size.")

    elif WATCHMORE_PF_LOW <= pf < GOLIVE_PF:
        print(f"  🟡 WATCH — PF={pf_str} between {WATCHMORE_PF_LOW} and {GOLIVE_PF}")
        print("     → Paper trade 2 more weeks. Check regime breakdown for drift.")
        print("     → Do NOT go live yet.")

    else:
        print(f"  🔴 NO GO — PF={pf_str} < {WATCHMORE_PF_LOW}")
        print("     → Structural issue detected. Do NOT go live.")
        print("     → Investigate: regime drift, TP/SL calibration, fee drag.")

    print()
    print("═" * 56)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Neuronova Paper Trading — Weekly KPI Report"
    )
    parser.add_argument("--symbol", default=None, help="Filter by symbol (e.g. BTCUSDT)")
    parser.add_argument("--weeks", type=int, default=1, help="Weeks elapsed (for decision gate)")
    parser.add_argument(
        "--by-regime",
        action="store_true",
        help="Show per-regime breakdown after main report",
    )
    args = parser.parse_args()

    df = load_trades(args.symbol)

    if df.empty:
        print("No trades found. Start the paper trader first:")
        print("  python Neuronova/execution/bybit_paper_runner.py")
        sys.exit(0)

    kpis = compute_kpis(df)
    print_report(kpis, weeks_elapsed=args.weeks)

    if args.by_regime and "regime" in df.columns:
        print()
        print("  By Regime:")
        print(f"  {'─'*40}")
        for regime_id, group in df.groupby("regime"):
            r_kpis = compute_kpis(group)
            pf_r = r_kpis["profit_factor"]
            pf_r_str = f"{pf_r:.2f}" if pf_r != float("inf") else "∞"
            print(
                f"    Regime {int(regime_id)}: "
                f"PF={pf_r_str} | WR={r_kpis['win_rate']:.1%} | "
                f"R:R={r_kpis['rr_achieved']:.2f} | n={r_kpis['trade_count']}"
            )
        print()

    if args.by_regime and "confidence" in df.columns:
        print("  By Confidence Bucket:")
        print(f"  {'─'*40}")
        df["conf_bucket"] = pd.cut(
            df["confidence"],
            bins=[0.65, 0.70, 0.75, 0.80, 1.0],
            labels=["0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80+"],
        )
        for bucket, group in df.groupby("conf_bucket", observed=True):
            c_kpis = compute_kpis(group)
            pf_c = c_kpis["profit_factor"]
            pf_c_str = f"{pf_c:.2f}" if pf_c != float("inf") else "∞"
            print(
                f"    {str(bucket):<12}: "
                f"PF={pf_c_str} | WR={c_kpis['win_rate']:.1%} | n={c_kpis['trade_count']}"
            )
        print()


if __name__ == "__main__":
    main()
