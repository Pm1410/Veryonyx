"""
Bybit Paper Runner — live paper trading loop for Neuronova.

Connects to Bybit Demo Trading account (real market data, simulated funds),
runs the full Specialists → RegimeRouter → Meta-King → TrailingExitManager
pipeline on every closed 15m candle, and logs results to monthly CSV files.

Setup:
    1. Create Bybit Demo account: https://www.bybit.com/en/demo-trade/
    2. Generate API keys with Derivatives read/write permissions
    3. Store in Neuronova/config/bybit_credentials.yaml (gitignored)
    4. Run: python Neuronova/execution/bybit_paper_runner.py

The runner will pause automatically when circuit breakers fire (7 consecutive
losses or -8% weekly drawdown). Check the console for status messages.
"""

import os
import sys
import time
import joblib
import yaml
import numpy as np
import pandas as pd
import ccxt
from datetime import datetime, timedelta

# Ensure project root is on sys.path for imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Neuronova.execution.circuit_breaker import CircuitBreaker, MODEL_RETRAIN_DAYS
from Neuronova.utils.paper_trade_logger import log_trade
from Neuronova.backtest.backtest_trailing_manager import TrailingExitManager, compute_tpsl
from Neuronova.backtest.full_architecture_backtest import kelly_position_size

from Neuronova.execution.specialist_council import SpecialistCouncil
from Neuronova.execution.live_features import build_live_feature_row, get_all_predictions_safe

# ── Constants ──────────────────────────────────────────────────────────────────
REGIME_THRESHOLDS = {0: 0.72, 1: 0.65, 2: 0.72}
FEE = 0.00075           # 0.075% per side (Bybit maker fee)
SYMBOL = "BTCUSDT"
INTERVAL = "15m"
INITIAL_CAPITAL = 10_000.0

CONFIG_PATH = os.path.join(PROJECT_ROOT, "Neuronova", "config", "inference_config.yaml")
META_KING_PATH_TEMPLATE = os.path.join(
    PROJECT_ROOT,
    "Neuronova/models/trained/Assets/{symbol}/{interval}/Meta King/meta_king/king_fold_0.pkl"
)
EXPECTED_PNL_TABLE_PATH = os.path.join(
    PROJECT_ROOT, "Neuronova", "logs", "backtest_expected_pnl_table.csv"
)


# ── Exchange Initialization ─────────────────────────────────────────────────────

def _load_credentials() -> dict:
    """Load Bybit demo API credentials from the gitignored secrets file."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    creds_path = cfg.get("exchange", {}).get("credentials_file", "")
    creds_full = os.path.join(PROJECT_ROOT, creds_path)

    if not os.path.exists(creds_full):
        raise FileNotFoundError(
            f"Credentials file not found: {creds_full}\n"
            "Create Neuronova/config/bybit_credentials.yaml with:\n"
            "  bybit_demo:\n"
            "    api_key: YOUR_KEY\n"
            "    api_secret: YOUR_SECRET"
        )

    with open(creds_full, "r") as f:
        creds = yaml.safe_load(f)

    return creds.get("bybit_demo", {})


def init_bybit_demo() -> tuple[ccxt.Exchange, ccxt.Exchange]:
    """
    Initialize and return Bybit exchange objects.

    CCXT 4.5.x has compatibility issues with Bybit's Demo Trading environment
    because it tries to load public markets using authenticated demo keys (which Bybit rejects).
    To fix this, we use a dual-exchange strategy:
      1. public_exchange: No keys, uses mainnet for public OHLCV data.
      2. private_exchange: Demo keys, uses api-demo.bybit.com for raw v5 private calls.
    """
    creds = _load_credentials()

    # 1. Public Exchange (for candles)
    public_exchange = ccxt.bybit({
        "enableRateLimit": True,
        "options": {"defaultType": "linear"},
    })

    # 2. Private Exchange (for demo orders and balance)
    private_exchange = ccxt.bybit({
        "apiKey": creds.get("api_key", ""),
        "secret": creds.get("api_secret", ""),
        "enableRateLimit": True,
        "options": {
            "defaultType": "linear",
        },
    })
    # Swap live URLs → demo trading URLs (api-demo.bybit.com)
    private_exchange.urls["api"] = private_exchange.urls["demotrading"]

    verify_demo_mode(private_exchange)
    return public_exchange, private_exchange


def verify_demo_mode(exchange: ccxt.Exchange) -> None:
    """
    Assert we are connected to a Bybit Demo account, not production.
    Tries multiple account types since Bybit Unified Trading Accounts (UTA)
    may report balance differently depending on account tier.
    Aborts if no balance can be confirmed — prevents accidental live trading.
    """
    try:
        # Bybit UTA can report balance under different account types.
        # Try each in sequence until we find a non-zero total equity.
        usdt_total = 0.0
        raw_balance = None

        # Use raw v5 endpoint to bypass CCXT's internal market loading
        raw_bal = exchange.private_get_v5_account_wallet_balance({"accountType": "UNIFIED"})
        for acct in raw_bal.get("result", {}).get("list", []):
            equity = float(acct.get("totalEquity", 0) or 0)
            if equity > 0:
                usdt_total = equity
                break

        if usdt_total == 0:
            # Try CONTRACT account as fallback for older demo setups
            raw_bal = exchange.private_get_v5_account_wallet_balance({"accountType": "CONTRACT"})
            for acct in raw_bal.get("result", {}).get("list", []):
                equity = float(acct.get("totalEquity", 0) or 0)
                if equity > 0:
                    usdt_total = equity
                    break

        if usdt_total == 0:
            # Print debug info so user can diagnose
            if raw_balance is not None:
                print("⚠️  Balance debug (raw keys):", list(raw_balance.keys())[:10])
                info = raw_balance.get("info", {})
                print("    info.result.list:", info.get("result", {}).get("list", [])[:2])
            raise RuntimeError(
                "Could not read a non-zero USDT balance from Bybit demo account.\n"
                "Possible causes:\n"
                "  1. API keys belong to a PRODUCTION account, not the Demo account\n"
                "     → Go to bybit.com/en/demo-trade/ and generate new API keys there\n"
                "  2. Demo account has not been funded\n"
                "     → Log into demo.bybit.com and add paper USDT from the Assets page\n"
                "  3. IP whitelist is blocking this request\n"
                "     → Remove IP restrictions from the demo API key settings"
            )

        print(f"✅ Bybit Demo mode confirmed | USDT balance: {usdt_total:,.2f}")

    except RuntimeError:
        raise
    except ccxt.AuthenticationError as e:
        raise RuntimeError(
            f"Bybit authentication failed: {e}\n"
            "Check that BYBIT_DEMO_API_KEY and BYBIT_DEMO_API_SECRET in\n"
            "Neuronova/config/bybit_credentials.yaml are correct demo account keys."
        ) from e


# ── Signal Loop ────────────────────────────────────────────────────────────────

def wait_for_candle_close(
    exchange: ccxt.Exchange, symbol: str, interval: str = "15m"
) -> tuple[list, list]:
    """
    Sleep until the current 15m candle closes, then return (prev_candle, current_candle).
    Adds 10-second buffer for exchange to finalize the candle data.

    Returns:
        (prev_candle, current_candle) — each is [timestamp, open, high, low, close, volume]
    """
    now = datetime.utcnow()
    seconds_in_candle = 15 * 60
    seconds_elapsed = (now.minute % 15) * 60 + now.second
    sleep_time = seconds_in_candle - seconds_elapsed + 10   # 10s confirmation buffer

    print(f"⏳ Waiting {sleep_time:.0f}s for 15m candle close "
          f"(current: {now.strftime('%H:%M:%S')} UTC)...")
    time.sleep(sleep_time)

    # Fetch 3 candles: index 0 = still forming, index 1 = prev closed, index 2 = current closed
    ohlcv = exchange.fetch_ohlcv(symbol, interval, limit=3)
    prev_candle    = ohlcv[1]   # previous confirmed-closed candle
    current_candle = ohlcv[2]   # just-closed candle

    ts = datetime.utcfromtimestamp(current_candle[0] / 1000).strftime("%Y-%m-%d %H:%M")
    print(f"🕯  Candle closed: {ts} | close={current_candle[4]:.2f} | prev_close={prev_candle[4]:.2f}")
    return prev_candle, current_candle


def build_candle_context_block(
    prev_candle: list, current_candle: list, features: dict
) -> dict:
    """
    Builds 6 explicit scalars from prev+current candle and the current feature dict.
    These are appended to df_features.iloc[-1] before specialist fan-out so every
    specialist AND the King automatically sees regime + momentum context.

    Args:
        prev_candle:    [ts, open, high, low, close, volume] of the previous closed candle
        current_candle: [ts, open, high, low, close, volume] of the just-closed candle
        features:       df_features.iloc[-1].to_dict() (contains latent_regime etc.)

    Returns:
        dict of 6 scalar enrichment columns to merge into the feature row.
    """
    _, prev_open, _, _, prev_close, _ = prev_candle
    _, curr_open, _, _, curr_close, _ = current_candle

    prev_open  = float(prev_open)
    prev_close = float(prev_close)
    curr_open  = float(curr_open)
    curr_close = float(curr_close)

    return {
        # Momentum / price gap between the two candles
        "candle_gap_pct": (curr_close - prev_close) / prev_close if prev_close != 0 else 0.0,
        # Conviction of the current candle (body size as fraction of open)
        "candle_body_pct": abs(curr_close - curr_open) / curr_open if curr_open != 0 else 0.0,
        # Direction of the current candle: +1 green, -1 red
        "candle_direction": 1.0 if curr_close > curr_open else -1.0,
        # Direction of the previous candle: +1 green, -1 red
        "prev_candle_direction": 1.0 if prev_close > prev_open else -1.0,
        # HMM regime from the current feature row (belt-and-suspenders alongside SSL embeddings)
        "prev_latent_regime": float(features.get("latent_regime", 1)),
        # Regime transition probability (uncertainty signal for the King)
        "prev_transition_prob": float(features.get("regime_transition_prob", 0.0)),
    }


# ── Order Management ───────────────────────────────────────────────────────────

# (Meta-King is now loaded by SpecialistCouncil)


def get_expected_pnl(regime: int, confidence: float, table: pd.DataFrame) -> float:
    """Look up expected PnL from the pre-computed backtest table."""
    bins = [0.65, 0.70, 0.75, 0.80, 1.0]
    labels = ["0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80+"]
    conf_bucket = None
    for i in range(len(bins) - 1):
        if bins[i] < confidence <= bins[i + 1]:
            conf_bucket = labels[i]
            break
    if conf_bucket is None:
        return 0.0

    row = table[(table["regime"] == regime) & (table["conf_bucket"] == conf_bucket)]
    if len(row) == 0:
        return 0.0
    return float(row["mean_pnl"].iloc[0])


def place_demo_order(
    exchange: ccxt.Exchange, symbol: str, direction: int, size: float
) -> dict:
    """
    Place a demo market order using raw Bybit v5 API.
    Returns the order dict on success, empty dict on failure.
    """
    side = "Buy" if direction == 1 else "Sell"
    # Convert ccxt symbol (e.g. BTC/USDT:USDT) back to Bybit symbol (BTCUSDT) if needed
    bybit_symbol = symbol.replace("/", "").replace(":USDT", "")
    try:
        order = exchange.private_post_v5_order_create({
            "category": "linear",
            "symbol": bybit_symbol,
            "side": side,
            "orderType": "Market",
            "qty": str(round(size, 6))
        })
        if str(order.get("retCode")) != "0":
            print(f"❌ Order API error: {order.get('retMsg')}")
            return {}

        # Since it's a raw market order, we don't get the fill price back instantly in the response
        # In a real system we'd fetch the trade history. For paper trading, we will just use the last candle close.
        # We return a dummy dict, the main loop will grab the current price.
        print(f"📋 Order placed: {side.upper()} {round(size, 6)} {bybit_symbol}")
        return {"id": order.get("result", {}).get("orderId"), "status": "closed"}
    except Exception as e:
        print(f"❌ Order placement failed: {e}")
        return {}


def close_position(
    exchange: ccxt.Exchange, symbol: str, position: dict, price: float
) -> float:
    """
    Close an open paper position and compute PnL after fees.
    Returns pnl_pct (positive = profit, negative = loss).
    """
    direction = position["direction"]
    entry_price = position["entry_price"]
    close_side = "sell" if direction == 1 else "buy"

    pnl_pct = (price - entry_price) / entry_price * direction - FEE * 2

    # Place the closing order (demo mode)
    try:
        size = position.get("size", 0.001)
        bybit_symbol = symbol.replace("/", "").replace(":USDT", "")
        exchange.private_post_v5_order_create({
            "category": "linear",
            "symbol": bybit_symbol,
            "side": "Sell" if close_side == "sell" else "Buy",
            "orderType": "Market",
            "qty": str(round(size, 6))
        })
    except Exception as e:
        print(f"⚠️  Close order error (PnL recorded anyway): {e}")

    return pnl_pct


# ── Main Loop ──────────────────────────────────────────────────────────────────

def run_paper_trading(symbol: str = SYMBOL, interval: str = INTERVAL) -> None:
    """
    Main paper trading loop. Runs indefinitely until interrupted.

    Press Ctrl+C to stop gracefully.
    """
    print("=" * 60)
    print("  NEURONOVA PAPER TRADING — BYBIT DEMO")
    print("=" * 60)

    # ── Initialize ────────────────────────────────────────────────
    public_exchange, private_exchange = init_bybit_demo()
    circuit_breaker = CircuitBreaker()
    
    # Load all models into RAM
    council = SpecialistCouncil(symbol, interval)
    capital = INITIAL_CAPITAL

    # Load expected PnL lookup table (built by full_architecture_backtest.py)
    expected_pnl_table = None
    if os.path.exists(EXPECTED_PNL_TABLE_PATH):
        expected_pnl_table = pd.read_csv(EXPECTED_PNL_TABLE_PATH)
        print(f"✅ Expected PnL table loaded: {len(expected_pnl_table)} rows")
    else:
        print(
            f"⚠️  Expected PnL table not found at {EXPECTED_PNL_TABLE_PATH}. "
            "Run full_architecture_backtest.py first to generate it. "
            "backtest_expected_pnl field will be 0.0 until then."
        )

    position = None
    trailing_exit = None
    start_time = datetime.utcnow()

    print(f"\n🚀 Starting paper trading loop | Symbol: {symbol} | Interval: {interval}")
    print("   Press Ctrl+C to stop.\n")

    while True:
        try:
            # ── Weekly reset (Monday 00:00 UTC) ───────────────────
            now = datetime.utcnow()
            if now.weekday() == 0 and now.hour == 0 and now.minute < 15:
                circuit_breaker.reset_weekly()

            # ── Retrain warning ────────────────────────────────────
            days_running = (now - start_time).days
            if days_running > 0 and days_running % MODEL_RETRAIN_DAYS == 0:
                print(
                    f"⚠️  {days_running} days elapsed — consider retraining models "
                    f"(MODEL_RETRAIN_DAYS = {MODEL_RETRAIN_DAYS})"
                )

            # ── Wait for next closed candle ────────────────────────
            t_loop_start = time.perf_counter()
            prev_candle, current_candle = wait_for_candle_close(
                public_exchange, symbol, interval
            )
            price = float(current_candle[4])   # close price of just-closed candle

            # ── Build features ────────────────────────────────────
            # Statelessly rebuild features from latest 200 candles
            t1 = time.perf_counter()
            try:
                df_features = build_live_feature_row(
                    public_exchange, symbol, council, interval
                )
                features = df_features.iloc[-1].to_dict()

                # Enrich the final row with the candle context block BEFORE fan-out
                # so every specialist and the King automatically see regime + momentum
                ctx_block = build_candle_context_block(
                    prev_candle, current_candle, features
                )
                for col, val in ctx_block.items():
                    df_features.loc[df_features.index[-1], col] = val
                features.update(ctx_block)   # keep local dict in sync

                # ── Parallel specialist fan-out (ThreadPool) ──────
                t2 = time.perf_counter()
                meta_row, failed_specialists = get_all_predictions_safe(
                    council, df_features
                )
                if meta_row is None:
                    print("⚠️  Too many specialist failures — skipping candle")
                    continue

                t3 = time.perf_counter()

            except Exception as e:
                print(f"⚠️  Feature extraction error: {e} — skipping candle")
                continue

            regime          = int(features.get("latent_regime", 1))
            transition_prob = float(features.get("regime_transition_prob", 0.0))
            atr             = float(features.get("atr_14_15m", price * 0.01))

            # ── Multi-Fold Meta-King signal ────────────────────────
            # Average predict_proba() across all 4 King folds for a smoother
            # consensus probability than any single fold
            try:
                feature_values = pd.DataFrame([meta_row])[council.meta_features]
                probs_list = [
                    fold.predict_proba(feature_values)[0]
                    for fold in council.meta_king_folds
                ]
                avg_probs = np.mean(probs_list, axis=0)
                prob_up, prob_neutral, prob_down = avg_probs[2], avg_probs[1], avg_probs[0]
            except Exception as e:
                print(f"⚠️  Meta-King prediction error: {e} — skipping candle")
                continue

            t4 = time.perf_counter()

            # Per-candle latency breakdown
            feat_ms  = (t2 - t1) * 1000
            spec_ms  = (t3 - t2) * 1000
            king_ms  = (t4 - t3) * 1000
            total_ms = (t4 - t_loop_start) * 1000
            print(
                f"⏱  Inference | features={feat_ms:.0f}ms | "
                f"specialists={spec_ms:.0f}ms | king={king_ms:.0f}ms | "
                f"total={total_ms:.0f}ms"
            )

            confidence       = max(prob_up, prob_down)
            direction_signal = 1 if prob_up > prob_down else -1

            # ── Exit check (if in position) ────────────────────────
            if position is not None and trailing_exit is not None:
                # Inject current signal probs into features for signal_flip check
                features_for_exit = features.copy()
                features_for_exit["prob_up"] = prob_up
                features_for_exit["prob_down"] = prob_down
                features_for_exit["entry_regime"] = position.get("regime", regime)

                exit_signal, reason = trailing_exit.check_exit(
                    position, features_for_exit, price
                )

                if exit_signal in ("CLOSE", "REDUCE_50%"):
                    pnl_pct = close_position(private_exchange, symbol, position, price)
                    circuit_breaker.record_trade(pnl_pct)

                    # Build full trade record for CSV
                    trade_record = {
                        **position,
                        "exit_price": price,
                        "pnl_pct": pnl_pct,
                        "exit_reason": reason,
                        "hours_held": position.get("hours_in_trade", 0),
                    }
                    log_trade(trade_record, symbol)

                    status = circuit_breaker.status()
                    print(
                        f"{'✅' if pnl_pct > 0 else '❌'} Trade closed | "
                        f"reason={reason} | PnL={pnl_pct:.3%} | "
                        f"streak={status['recent_loss_streak']}/7 | "
                        f"week_pnl={status['weekly_pnl']:.2%}"
                    )

                    position = None
                    trailing_exit = None

            # ── Entry check ────────────────────────────────────────
            if position is None and circuit_breaker.should_trade():
                threshold = REGIME_THRESHOLDS.get(regime, 0.65)
                # Reduce Kelly sizing in uncertain regimes (high transition probability)
                max_kelly = 0.10 if transition_prob > 0.35 else 0.20

                if confidence >= threshold:
                    direction = direction_signal
                    tp_pct, sl_pct, rr = compute_tpsl(features, direction=direction, price=price)

                    if tp_pct is not None and rr is not None and rr >= 2.0:
                        # Look up expected PnL from backtest baseline
                        expected_pnl = 0.0
                        if expected_pnl_table is not None:
                            expected_pnl = get_expected_pnl(regime, confidence, expected_pnl_table)

                        size = kelly_position_size(confidence, rr, capital, max_kelly)
                        order = place_demo_order(private_exchange, symbol, direction, size / price)
                        entry_price = float(
                            order.get("average") or order.get("price") or price
                        )

                        position = {
                            "timestamp": datetime.utcnow().isoformat(),
                            "symbol": symbol,
                            "direction": direction,
                            "entry_price": entry_price,
                            "exit_price": 0.0,
                            "pnl_pct": 0.0,
                            "exit_reason": "",
                            "confidence": confidence,
                            "regime": regime,
                            "atr_at_entry": atr,
                            "tp_set": tp_pct,
                            "sl_set": sl_pct,
                            "hours_in_trade": 0.0,
                            "size": size / price,
                            "backtest_expected_pnl": expected_pnl,
                        }
                        trailing_exit = TrailingExitManager(tp=tp_pct, sl=sl_pct)
                        dir_str = "LONG 📈" if direction == 1 else "SHORT 📉"
                        print(
                            f"🎯 Entry | {dir_str} | conf={confidence:.3f} | "
                            f"regime={regime} | tp={tp_pct:.3%} | sl={sl_pct:.3%} | rr={rr:.2f}"
                        )
                    else:
                        print(
                            f"⏭  Signal {confidence:.3f} conf but R:R {rr} < 2.0 — skipping"
                        )
                else:
                    print(
                        f"⏭  Confidence {confidence:.3f} < threshold {threshold:.3f} "
                        f"(regime={regime}) — waiting"
                    )

            # ── Update hours in trade ──────────────────────────────
            if position is not None:
                position["hours_in_trade"] = position.get("hours_in_trade", 0) + 0.25

        except KeyboardInterrupt:
            print("\n\n🛑 Paper trading stopped by user.")
            if position is not None:
                print(
                    f"⚠️  Open position at exit: {position['symbol']} "
                    f"{'LONG' if position['direction'] == 1 else 'SHORT'} "
                    f"@ {position['entry_price']:.2f} | "
                    f"hours_in_trade={position.get('hours_in_trade', 0):.1f}h"
                )
            print(f"📊 Circuit breaker status: {circuit_breaker.status()}")
            break

        except Exception as e:
            print(f"❌ Error in main loop: {e}")
            print("   Sleeping 60s before retry...")
            time.sleep(60)
            continue


if __name__ == "__main__":
    run_paper_trading()
