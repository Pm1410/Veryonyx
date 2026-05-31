# Clean CLI wrapper for Darwin evolutionary backtests routing to the high-fidelity stress tester.
import os
import sys
import argparse

# Add parent directory of backtest/ to path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.backtest_king import run_king_backtest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="🧬 Darwin Evolutionary Backtest Engine")
    parser.add_argument("--symbols",  nargs="+", default=["BTCUSDT"], help="Symbols to backtest (or space-separated list)")
    parser.add_argument("--interval", type=str,   default="15m", help="Timeframe/Interval")
    parser.add_argument("--model",    type=str,   default="darwin_0", help="Darwin model key (darwin_0, darwin_1, etc.)")
    parser.add_argument("--tp",       type=float, default=0.015, help="Take profit percentage")
    parser.add_argument("--sl",       type=float, default=0.005, help="Stop loss percentage")
    parser.add_argument("--conf-min", type=float, default=0.60, help="Confidence threshold")
    parser.add_argument("--use-dynamic", action="store_true", help="Use dynamic ATR-based TP and SL")
    parser.add_argument("--tp-mult", type=float, default=1.5, help="ATR multiplier for dynamic TP")
    parser.add_argument("--sl-mult", type=float, default=2.0, help="ATR multiplier for dynamic SL")
    args = parser.parse_args()

    for sym in args.symbols:
        # Standardize the symbol (remove colons or slashes)
        normalized = sym.replace("/", "").replace(":USDT", "").replace(":", "")
        run_king_backtest(
            symbol=normalized,
            interval=args.interval,
            tp=args.tp,
            sl=args.sl,
            conf_min=args.conf_min,
            model=args.model,
            use_dynamic=args.use_dynamic,
            tp_mult=args.tp_mult,
            sl_mult=args.sl_mult
        )
