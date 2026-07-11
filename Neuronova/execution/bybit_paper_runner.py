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
import json
import joblib
import yaml
import numpy as np
import pandas as pd
import ccxt
from collections import deque
from datetime import datetime, timedelta

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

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
# BTC conf=0.75 validated (with Darwin RL): post-2024 PF 2.51, max DD 2.2%
REGIME_THRESHOLDS = {0: 0.60, 1: 0.60, 2: 0.60}
FEE = 0.0002            # 0.02% per side (Bybit maker fee via Limit orders)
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

def update_runner_telemetry(symbol: str, status: str, next_close: datetime = None, last_inference: dict = None, capital: float = None) -> None:
    """Write runner telemetry status and last inference details to a local JSON file."""
    telemetry_file = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "runner_telemetry.json")
    
    # Load existing telemetry if it exists to preserve historical data
    existing = {}
    if os.path.exists(telemetry_file):
        try:
            with open(telemetry_file, "r") as f:
                existing = json.load(f)
        except Exception:
            pass
            
    next_close_str = None
    if next_close:
        next_close_str = f"{next_close.isoformat()}Z"
    else:
        existing_val = existing.get("next_candle_close_utc")
        if existing_val and not existing_val.endswith("Z"):
            next_close_str = f"{existing_val}Z"
        else:
            next_close_str = existing_val

    # Build equity dict — use provided value or preserve existing
    equity_info = existing.get("equity")
    if capital is not None:
        equity_info = {
            "capital":          round(float(capital), 2),
            "initial_capital":  INITIAL_CAPITAL,
            "total_return_pct": round((float(capital) - INITIAL_CAPITAL) / INITIAL_CAPITAL, 6),
        }

    telemetry = {
        "status": status,
        "next_candle_close_utc": next_close_str,
        "last_update_utc": f"{datetime.utcnow().isoformat()}Z",
        "last_inference": last_inference or existing.get("last_inference"),
        "equity": equity_info,
    }
    
    try:
        os.makedirs(os.path.dirname(telemetry_file), exist_ok=True)
        with open(telemetry_file, "w") as f:
            json.dump(telemetry, f, indent=4, cls=NumpyEncoder)
    except Exception as e:
        print(f"⚠️ Failed to write runner telemetry: {e}")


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
        "timeout": 30000,
        "options": {"defaultType": "linear"},
    })

    # 2. Private Exchange (for demo orders and balance)
    private_exchange = ccxt.bybit({
        "apiKey": creds.get("api_key", ""),
        "secret": creds.get("api_secret", ""),
        "enableRateLimit": True,
        "timeout": 30000,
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
    exchange: ccxt.Exchange, symbol: str, interval: str = "15m",
    intra_candle_callback=None
) -> tuple[list, list]:
    """
    Sleep until the current 15m candle closes, then return (prev_candle, current_candle).
    Adds 10-second buffer for exchange to finalize the candle data.
    Now actively polls every 10s to evaluate mid-candle risk management!
    """
    now = datetime.utcnow()
    seconds_in_candle = 15 * 60
    seconds_elapsed = (now.minute % 15) * 60 + now.second
    sleep_time = seconds_in_candle - seconds_elapsed + 10   # 10s confirmation buffer
    target_time = now + timedelta(seconds=sleep_time)

    # Update telemetry to WAITING
    update_runner_telemetry(symbol, "WAITING", target_time)

    print(f"⏳ Waiting {sleep_time:.0f}s for 15m candle close "
          f"(current: {now.strftime('%H:%M:%S')} UTC)...")
          
    start_wait = time.perf_counter()
    while True:
        elapsed = time.perf_counter() - start_wait
        remaining = sleep_time - elapsed
        if remaining <= 0:
            break
            
        if intra_candle_callback:
            try:
                intra_candle_callback()
            except Exception as e:
                print(f"⚠️ Intra-candle exit check failed: {e}")
                
        # Heartbeat telemetry update
        update_runner_telemetry(symbol, "WAITING", target_time, capital=None)
        
        time.sleep(min(10.0, remaining))

    # Fetch 3 candles: index 0 = still forming, index 1 = prev closed, index 2 = current closed
    max_retries = 3
    for attempt in range(max_retries):
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, interval, limit=3)
            break
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"⚠️  Candle fetch rate limit/error: {e}. Retrying in 5s...")
                time.sleep(5)
            else:
                raise Exception(f"Failed to fetch candle after {max_retries} attempts: {e}")
                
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


def _round_qty(size: float, price: float) -> str:
    """Dynamically round quantity to match Bybit step sizes based on asset price."""
    if price > 10000: return f"{size:.3f}"  # BTC: 0.001
    if price > 500:   return f"{size:.2f}"  # ETH: 0.01
    return f"{size:.1f}"                    # SOL: 0.1

def _round_price(price: float) -> str:
    """Round price to match Bybit tick sizes based on asset type."""
    if price > 10000: return f"{price:.1f}"
    if price > 500:   return f"{price:.2f}"
    return f"{price:.3f}"

def place_demo_order(
    exchange: ccxt.Exchange, symbol: str, direction: int, size: float, price: float, tp_price: float = None, sl_price: float = None
) -> dict:
    """
    Place a demo Limit order (Maker) using raw Bybit v5 API.
    Returns the order dict on success, empty dict on failure.
    """
    side = "Buy" if direction == 1 else "Sell"
    # Convert ccxt symbol (e.g. BTC/USDT:USDT) back to Bybit symbol (BTCUSDT) if needed
    bybit_symbol = symbol.replace("/", "").replace(":USDT", "")
    try:
        payload = {
            "category": "linear",
            "symbol": bybit_symbol,
            "side": side,
            "orderType": "Limit",
            "qty": _round_qty(size, price),
            "price": _round_price(price),
            "timeInForce": "GTC"
        }
        if tp_price is not None:
            payload["takeProfit"] = _round_price(tp_price)
        if sl_price is not None:
            payload["stopLoss"] = _round_price(sl_price)

        order = exchange.private_post_v5_order_create(payload)
        if str(order.get("retCode")) != "0":
            print(f"❌ Order API error: {order.get('retMsg')}")
            return {}

        tp_str = f" | TP: ${payload['takeProfit']}" if tp_price else ""
        sl_str = f" | SL: ${payload['stopLoss']}" if sl_price else ""
        print(f"📋 Limit Order placed (Maker): {side.upper()} {round(size, 6)} {bybit_symbol} @ ${price:.2f}{tp_str}{sl_str}")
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

    # Place the closing Market order (demo mode)
    try:
        size = position.get("size", 0.001)
        bybit_symbol = symbol.replace("/", "").replace(":USDT", "")
        payload = {
            "category": "linear",
            "symbol": bybit_symbol,
            "side": "Sell" if close_side == "sell" else "Buy",
            "orderType": "Market",
            "qty": _round_qty(size, price),
            "reduceOnly": True
        }
        exchange.private_post_v5_order_create(payload)
    except Exception as e:
        print(f"⚠️  Close order error (PnL recorded anyway): {e}")

    return pnl_pct


# ── Main Loop ──────────────────────────────────────────────────────────────────

class RegimeHysteresis:
    def __init__(self, min_candles=3):
        self.min_candles = min_candles
        self.confirmed_regime = 1      # last stable regime
        self.candidate_regime = None
        self.candidate_count = 0
    
    def update(self, raw_regime):
        if raw_regime == self.confirmed_regime:
            self.candidate_regime = None
            self.candidate_count = 0
            return self.confirmed_regime
        
        if raw_regime == self.candidate_regime:
            self.candidate_count += 1
        else:
            self.candidate_regime = raw_regime
            self.candidate_count = 1
        
        if self.candidate_count >= self.min_candles:
            old = self.confirmed_regime
            self.confirmed_regime = self.candidate_regime
            self.candidate_regime = None
            self.candidate_count = 0
            print(f"✅ Regime confirmed: {old} → {self.confirmed_regime} (after {self.min_candles} candles)")
        
        return self.confirmed_regime

class LatencyTracker:
    def __init__(self, warn_ms=1500):
        self.warn_ms = warn_ms
        self.history = deque(maxlen=100)
    
    def measure(self, candle_close_ts_ms):
        order_sent_ms = int(time.time() * 1000)
        latency_ms = order_sent_ms - candle_close_ts_ms
        self.history.append(latency_ms)
        
        status = "✅" if latency_ms < self.warn_ms else "🚨"
        avg_lat = np.mean(self.history) if self.history else 0
        p95_lat = np.percentile(self.history, 95) if len(self.history) >= 20 else 0
        print(f"{status} Latency: {latency_ms}ms (avg: {avg_lat:.0f}ms, p95: {p95_lat:.0f}ms)")
        
        if latency_ms > self.warn_ms:
            print(f"⚠️ Latency exceeded {self.warn_ms}ms threshold!")
        
        return latency_ms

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

    hysteresis = RegimeHysteresis(min_candles=3)
    latency_tracker = LatencyTracker(warn_ms=1500)

    # ── Load compounding equity ────────────────────────────────────
    # Capital compounds after every trade — grows with profits, shrinks with losses
    equity_file = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "equity.json")
    capital = INITIAL_CAPITAL
    if os.path.exists(equity_file):
        try:
            with open(equity_file, "r") as f:
                eq = json.load(f)
            capital = float(eq.get("capital", INITIAL_CAPITAL))
            peak    = float(eq.get("peak_capital", capital))
            print(f"💰 Loaded equity: ${capital:,.2f}  (peak: ${peak:,.2f})")
        except Exception as e:
            print(f"⚠️ Could not load equity file: {e} — starting fresh at ${INITIAL_CAPITAL:,.2f}")
            capital = INITIAL_CAPITAL
    else:
        print(f"💰 Starting fresh paper capital: ${capital:,.2f}")

    # Load expected PnL lookup table (built by full_architecture_backtest.py)
    expected_pnl_table = None
    expected_pnl_path = os.path.join(PROJECT_ROOT, "Neuronova", "logs", f"backtest_expected_pnl_table_{symbol}.csv")
    if os.path.exists(expected_pnl_path):
        expected_pnl_table = pd.read_csv(expected_pnl_path)
        print(f"✅ Expected PnL table loaded for {symbol}: {len(expected_pnl_table)} rows")
    else:
        print(
            f"⚠️  Expected PnL table not found at {expected_pnl_path}. "
            "Run full_architecture_backtest.py --symbol {symbol} first to generate it. "
            "backtest_expected_pnl field will be 0.0 until then."
        )

    state_file = os.path.join(PROJECT_ROOT, "Neuronova", "data", "live_temp", symbol, "active_position.json")
    position = None
    trailing_exit = None
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                saved_state = json.load(f)
            position = saved_state.get("position")
            exit_data = saved_state.get("trailing_exit")
            if position and exit_data:
                trailing_exit = TrailingExitManager.from_dict(exit_data)
                dir_str = "LONG 📈" if position["direction"] == 1 else "SHORT 📉"
                print(f"🔄 Resumed active position: {dir_str} from {position['entry_price']}")
        except Exception as e:
            print(f"⚠️ Failed to load active position state: {e}")
            position = None
            trailing_exit = None
    start_time = datetime.utcnow()

    print(f"\n🚀 Starting paper trading loop | Symbol: {symbol} | Interval: {interval}")
    print("   Press Ctrl+C to stop.\n")

    # Initialize telemetry file
    update_runner_telemetry(symbol, "STARTING", datetime.utcnow(), capital=capital)

    features = {}
    peak_capital = capital

    def check_intra_candle_exits():
        nonlocal position, trailing_exit, capital, peak_capital
        if position is not None and trailing_exit is not None:
            # Fetch live price for intra-candle checks
            ticker = public_exchange.fetch_ticker(symbol)
            live_price = float(ticker['last'])
            
            # ── Strategy 2: Partial Profit Lock (Intra-candle) ──
            if not position.get("partial_taken", False):
                tp_set = position.get("tp_set", 0.0)
                current_pnl = (live_price - position["entry_price"]) / position["entry_price"] * position["direction"]
                if tp_set > 0 and current_pnl >= tp_set * 0.50:
                    half_size = position["size"] * 0.5
                    try:
                        close_dir = -1 if position["direction"] == 1 else 1
                        place_demo_order(private_exchange, symbol, close_dir, half_size, live_price)
                    except Exception as e:
                        print(f"⚠️ Partial close order failed: {e}")

                    partial_pnl = current_pnl - FEE * 2
                    partial_record = {**position, "exit_price": live_price, "pnl_pct": partial_pnl,
                                      "exit_reason": "partial_lock_50pct", "hours_held": position.get("hours_in_trade", 0)}
                    log_trade(partial_record, symbol)

                    position["partial_taken"] = True
                    position["size"]          = half_size
                    position["sl_set"]        = FEE * 2
                    trailing_exit.sl          = FEE * 2

                    dir_str = "LONG" if position["direction"] == 1 else "SHORT"
                    print(f"🔒 Partial lock | {symbol} {dir_str} | Banked 50% at {partial_pnl:.3%} | SL → breakeven")

            # ── Main Exit Check (Intra-candle) ──
            features_for_exit = features.copy()
            features_for_exit["entry_regime"] = position.get("regime", 1)

            exit_signal, reason = trailing_exit.check_exit(
                position, features_for_exit, live_price
            )

            if exit_signal in ("CLOSE", "REDUCE_50%"):
                pnl_pct = close_position(private_exchange, symbol, position, live_price)
                circuit_breaker.record_trade(pnl_pct)

                trade_record = {
                    **position,
                    "exit_price": live_price,
                    "pnl_pct": pnl_pct,
                    "exit_reason": f"INTRA_{reason}",
                    "hours_held": position.get("hours_in_trade", 0),
                }
                log_trade(trade_record, symbol)

                status = circuit_breaker.status()
                print(
                    f"{'✅' if pnl_pct > 0 else '❌'} Trade closed (INTRA-CANDLE) | "
                    f"reason={reason} | PnL={pnl_pct:.3%} | "
                    f"week_pnl={status['weekly_pnl']:.2%}"
                )

                position = None
                trailing_exit = None

                # Compound equity update
                trade_size = float(trade_record.get("size", 0.0))
                trade_entry = float(trade_record.get("entry_price", live_price))
                position_value = trade_size * trade_entry
                pnl_usd = pnl_pct * position_value
                capital = max(capital + pnl_usd, INITIAL_CAPITAL * 0.10)
                peak_capital = max(capital, peak_capital)
                
                # Save equity to disk
                try:
                    os.makedirs(os.path.dirname(equity_file), exist_ok=True)
                    with open(equity_file, "w") as f:
                        json.dump({
                            "symbol": symbol,
                            "capital": round(capital, 6),
                            "peak_capital": round(peak_capital, 6),
                            "last_trade_pnl_pct": round(pnl_pct, 6),
                            "last_trade_pnl_usd": round(pnl_usd, 4),
                            "total_return_pct": round((capital - INITIAL_CAPITAL) / INITIAL_CAPITAL, 6),
                            "updated_at": datetime.utcnow().isoformat() + "Z",
                        }, f, indent=4, cls=NumpyEncoder)
                except Exception as e:
                    print(f"⚠️ Failed to save equity: {e}")
                
                # Clear active position state
                try:
                    with open(state_file, "w") as f:
                        json.dump({}, f)
                except: pass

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
            prev_candle, current_candle = wait_for_candle_close(
                public_exchange, symbol, interval,
                intra_candle_callback=check_intra_candle_exits
            )
            t_loop_start = time.perf_counter()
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

            raw_regime = int(features.get("latent_regime", 1))
            regime = hysteresis.update(raw_regime)
            transition_prob = float(features.get("regime_transition_prob", 0.0))
            # Try different possible ATR column names or keys
            atr_val = features.get("atr_14")
            if atr_val is None or pd.isna(atr_val):
                atr_val = features.get("atr_14_15m")
            if atr_val is None or pd.isna(atr_val):
                atr_val = features.get("current_atr")
            if atr_val is None or pd.isna(atr_val):
                atr_val = price * 0.01
            atr = float(atr_val)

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
            # Use uniform 0.60 threshold across all assets from REGIME_THRESHOLDS
            threshold = REGIME_THRESHOLDS.get(regime, 0.60)

            # Update telemetry with last_inference details
            last_inference = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "features_ms": float(feat_ms),
                "specialists_ms": float(spec_ms),
                "king_ms": float(king_ms),
                "total_ms": float(total_ms),
                "prob_up": float(prob_up),
                "prob_neutral": float(prob_neutral),
                "prob_down": float(prob_down),
                "confidence": float(confidence),
                "direction": int(direction_signal),
                "regime": int(regime),
                "transition_prob": float(transition_prob),
                "threshold": float(threshold),
                "atr": float(atr),
                "price": float(price)
            }
            update_runner_telemetry(symbol, "INFERENCE", None, last_inference, capital=capital)

            # ── Exit check (if in position) ────────────────────────
            if position is not None and trailing_exit is not None:

                # ── Strategy 2: Partial Profit Lock ───────────────────
                # When unrealised PnL >= 50% of TP and partial not taken yet:
                # close half the position, move SL to breakeven
                if not position.get("partial_taken", False):
                    tp_set = position.get("tp_set", 0.0)
                    current_pnl = (price - position["entry_price"]) / position["entry_price"] * position["direction"]
                    if tp_set > 0 and current_pnl >= tp_set * 0.50:
                        # Close half at current price
                        half_size = position["size"] * 0.5
                        try:
                            close_dir = -1 if position["direction"] == 1 else 1
                            place_demo_order(private_exchange, symbol, close_dir, half_size, price)
                        except Exception as e:
                            print(f"⚠️ Partial close order failed: {e}")

                        partial_pnl = current_pnl - FEE * 2
                        partial_record = {**position, "exit_price": price, "pnl_pct": partial_pnl,
                                          "exit_reason": "partial_lock_50pct", "hours_held": position.get("hours_in_trade", 0)}
                        log_trade(partial_record, symbol)

                        # Update position: mark partial taken, shrink size, move SL to breakeven
                        position["partial_taken"] = True
                        position["size"]          = half_size
                        position["sl_set"]        = FEE * 2  # breakeven SL — only lose fees at worst
                        trailing_exit.sl          = FEE * 2

                        dir_str = "LONG" if position["direction"] == 1 else "SHORT"
                        print(f"🔒 Partial lock | {symbol} {dir_str} | Banked 50% at {partial_pnl:.3%} | SL → breakeven")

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

                    # ── Compound equity update ─────────────────────
                    # Apply PnL to capital base so Kelly sizing grows
                    # pnl_pct already has fees deducted from close_position()
                    trade_size = float(trade_record.get("size", 0.0))
                    trade_entry = float(trade_record.get("entry_price", price))
                    position_value = trade_size * trade_entry   # USD value of the position
                    pnl_usd = pnl_pct * position_value
                    capital = max(capital + pnl_usd, INITIAL_CAPITAL * 0.10)  # Floor at 10% of initial
                    peak_capital = capital  # Track all-time peak for drawdown reporting

                    # Save equity to disk (survives restarts)
                    try:
                        os.makedirs(os.path.dirname(equity_file), exist_ok=True)
                        with open(equity_file, "w") as f:
                            json.dump({
                                "symbol":       symbol,
                                "capital":      round(capital, 6),
                                "peak_capital": round(peak_capital, 6),
                                "last_trade_pnl_pct": round(pnl_pct, 6),
                                "last_trade_pnl_usd": round(pnl_usd, 4),
                                "total_return_pct": round((capital - INITIAL_CAPITAL) / INITIAL_CAPITAL, 6),
                                "updated_at":   datetime.utcnow().isoformat() + "Z",
                            }, f, indent=4, cls=NumpyEncoder)
                        print(f"   💰 Equity: ${capital:,.2f} ({'+' if pnl_usd >= 0 else ''}{pnl_usd:.2f} USD | {'+' if pnl_pct >= 0 else ''}{pnl_pct:.2%})")
                    except Exception as e:
                        print(f"⚠️ Failed to save equity: {e}")

                    # Delete persisted position state since trade is closed
                    if os.path.exists(state_file):
                        try:
                            os.remove(state_file)
                        except Exception as e:
                            print(f"⚠️ Failed to delete state file: {e}")

            # ── Entry check ────────────────────────────────────────
            rejection_reason = None
            if position is not None:
                rejection_reason = "Already in position"
            elif not circuit_breaker.should_trade():
                rejection_reason = "Circuit Breaker active"
            else:
                min_rr = 2.0
                # Symbol-specific overrides
                if symbol in ["SOLUSDT", "ETHUSDT", "BTCUSDT", "BNBUSDT", "AVAXUSDT", "DOGEUSDT"]:
                    # Compute rolling volume percentile
                    vol_pct_series = df_features["volume"].rolling(120).rank(pct=True)
                    current_vol_pct = float(vol_pct_series.iloc[-1])
                    
                    # Fetch rolling open interest percentile
                    try:
                        oi_history = public_exchange.fetch_open_interest_history(symbol, interval, limit=200)
                        oi_values = [float(o["openInterestAmount"]) for o in oi_history]
                        oi_df = pd.Series(oi_values)
                        oi_pct_series = oi_df.pct_change().rolling(120).rank(pct=True)
                        current_oi_pct = float(oi_pct_series.iloc[-1])
                    except Exception as e:
                        print(f"⚠️ Failed to fetch open interest: {e}")
                        current_oi_pct = 0.0  # fallback to let it pass
                    
                    # Veil-R constraints bypassed per user request
                    conf_thresh = 0.60
                    
                    if confidence < conf_thresh:
                        rejection_reason = f"Low confidence ({confidence:.2f} < {conf_thresh:.2f})"
                        print(f"⏳ Low confidence block: {symbol} conf={confidence:.2f} < thresh={conf_thresh:.2f}")
                    else:
                        # is_veil_ok = (current_vol_pct > vol_thresh) and (current_oi_pct < oi_thresh)
                        # is_bull_grind = ...
                        # entry_allowed = is_veil_ok or is_bull_grind
                        entry_allowed = True
                        if not entry_allowed:
                            rejection_reason = f"{symbol} gates failed (veil bypassed)"
                            print(f"⏳ {rejection_reason}")
                else:
                    threshold = 0.60
                    
                    # Signal Stacking (HTF Trend Filter)
                    close_1h = float(features.get("close_1h", price))
                    ema_1h   = float(features.get("ema_50_1h", price))
                    trend_aligned = (direction_signal == 1 and close_1h > ema_1h) or (direction_signal == -1 and close_1h < ema_1h)
                    
                    if confidence < threshold:
                        rejection_reason = f"Low confidence ({confidence:.2f} < {threshold:.2f})"
                        print(f"⏳ Low confidence block: {symbol} conf={confidence:.2f} < thresh={threshold:.2f}")
                    elif not trend_aligned:
                        print(f"⏳ Trend filter block: {symbol} 15m signal is {'LONG' if direction_signal == 1 else 'SHORT'} but 1h trend is not aligned (close_1h={close_1h:.2f}, ema_50_1h={ema_1h:.2f})")
                        rejection_reason = "1h Trend not aligned"

                if not rejection_reason:
                    direction = direction_signal
                    
                    tp_pct, sl_pct, rr = compute_tpsl(features, direction=direction, price=price, symbol=symbol, interval=interval)
                    
                    # 4h alignment for Dynamic TP Extension
                    close_4h = float(features.get("close_4h", price))
                    ema_4h   = float(features.get("ema_50_4h", price))
                    trend_aligned_4h = (direction_signal == 1 and close_4h > ema_4h) or (direction_signal == -1 and close_4h < ema_4h)
                        
                    if tp_pct is None or rr is None or rr < min_rr:
                        if rr is not None:
                            print(f"⏳ R:R Gate block: {symbol} Computed R:R {rr:.2f} < {min_rr}")
                            rejection_reason = f"Poor R:R ({rr:.2f} < {min_rr})"
                        else:
                            print(f"⏳ ATR Gate block: {symbol} ATR volatility too low")
                            rejection_reason = "ATR volatility too low"
                    else:
                        # ── Strategy 1: Dynamic TP Extension ─────────────────
                        # When all 3 timeframes align (15m + 1h + 4h), extend TP by 1.4×
                        # SL is unchanged — zero additional downside risk
                        if trend_aligned_4h:
                            tp_pct = tp_pct * 1.4
                            print(f"🚀 Triple-stack confirmed (15m+1h+4h)! TP extended to {tp_pct:.3%}")

                        # Look up expected PnL from backtest baseline
                        expected_pnl = 0.0
                        if expected_pnl_table is not None:
                            expected_pnl = get_expected_pnl(regime, confidence, expected_pnl_table)

                        # Regime-conditional base Cap: Bearish/Bullish get 0.25, Neutral gets 0.20
                        # Scale down base cap if transition probability is high (noisy regime change incoming)
                        base_cap = 0.25 if regime in (0, 2) else 0.20
                        max_kelly = base_cap * 0.5 if transition_prob > 0.35 else base_cap
                        
                        if symbol in ["SOLUSDT", "ETHUSDT", "BTCUSDT"]:
                            RISK_PER_TRADE = 0.0048
                            size_mult = 0.0
                            CONFIDENCE_TIERS = {0.80: 1.0, 0.65: 0.75, 0.55: 0.50, 0.45: 0.30}
                            for thresh, mult in sorted(CONFIDENCE_TIERS.items(), reverse=True):
                                if confidence >= thresh:
                                    size_mult = mult; break
                            
                            # Regime vol filter — halve size in high-vol regime
                            closes_all = df_features["close"].values
                            log_ret = np.diff(np.log(closes_all + 1e-9))
                            vol_roll = pd.Series(log_ret).rolling(50).std().fillna(method="bfill").values
                            cur_vol = vol_roll[-1]
                            vol_median = np.median(vol_roll[vol_roll > 0])
                            if cur_vol > 1.5 * vol_median:
                                size_mult *= 0.5
                                print(f"⚠️ High volatility detected (cur_vol={cur_vol:.5f} > 1.5*median={1.5*vol_median:.5f}) - Halving position size")
                            
                            size = capital * (RISK_PER_TRADE * size_mult) / sl_pct
                        else:
                            size = kelly_position_size(confidence, rr, capital, max_kelly)
                        
                        tp_price = price * (1 + tp_pct) if direction == 1 else price * (1 - tp_pct)
                        sl_price = price * (1 - sl_pct) if direction == 1 else price * (1 + sl_pct)
                        
                        order = place_demo_order(private_exchange, symbol, direction, size / price, price, tp_price=tp_price, sl_price=sl_price)
                        entry_price = float(
                            order.get("average") or order.get("price") or price
                        )

                        position = {
                            "timestamp": datetime.utcnow().isoformat() + "Z",
                            "symbol": symbol,
                            "direction": int(direction),
                            "entry_price": float(entry_price),
                            "exit_price": 0.0,
                            "pnl_pct": 0.0,
                            "exit_reason": "",
                            "confidence": float(confidence),
                            "regime": int(regime),
                            "atr_at_entry": float(atr),
                            "tp_set": float(tp_pct),
                            "sl_set": float(sl_pct),
                            "hours_in_trade": 0.0,
                            "size": float(size / price),
                            "backtest_expected_pnl": float(expected_pnl),
                            "partial_taken": False,
                            "triple_stack": trend_aligned_4h,
                        }
                        trailing_exit = TrailingExitManager(tp=tp_pct, sl=sl_pct, symbol=symbol, interval=interval)
                        dir_str = "LONG 📈" if direction == 1 else "SHORT 📉"
                        stack_tag = " [3×STACK]" if trend_aligned_4h else ""
                        print(
                            f"🎯 Entry{stack_tag} | {dir_str} | conf={confidence:.3f} | "
                            f"regime={regime} | tp={tp_pct:.3%} | sl={sl_pct:.3%} | rr={rr:.2f}"
                        )

            # ── Update hours in trade & Print Status ───────────────
            if position is not None:
                position["hours_in_trade"] = position.get("hours_in_trade", 0) + 0.25
                
                # Calculate current PnL
                direction = position["direction"]
                entry_price = position["entry_price"]
                if direction == 1:
                    current_pnl = (price - entry_price) / entry_price
                else:
                    current_pnl = (entry_price - price) / entry_price
                    
                dir_str = "LONG 📈" if direction == 1 else "SHORT 📉"
                print(
                    f"💼 CURRENT POSITION | {dir_str} | Entry: {entry_price:.2f} | Current: {price:.2f} | "
                    f"PnL: {current_pnl:.3%} | TP: {position['tp_set']:.3%} | SL: {position['sl_set']:.3%} | "
                    f"Hours: {position['hours_in_trade']:.2f}h"
                )

                # --- Persist state to disk ---
                try:
                    with open(state_file, "w") as f:
                        json.dump({
                            "position": position,
                            "trailing_exit": trailing_exit.to_dict() if trailing_exit else None
                        }, f, indent=4, cls=NumpyEncoder)
                except Exception as e:
                    print(f"⚠️ Failed to save state to disk: {e}")

            if rejection_reason:
                last_inference["rejection_reason"] = rejection_reason
                # Update telemetry again so the frontend receives the rejection reason
                update_runner_telemetry(symbol, "WAITING", None, last_inference, capital=capital)

            latency_tracker.measure(current_candle[0] + 15 * 60 * 1000)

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
    import argparse
    parser = argparse.ArgumentParser(description="Neuronova Live Paper Trader")
    parser.add_argument("--symbol", type=str, default="BTCUSDT", help="Trading pair symbol (e.g., BTCUSDT, ETHUSDT)")
    parser.add_argument("--interval", type=str, default="15m", help="Candle timeframe interval")
    args = parser.parse_args()
    
    run_paper_trading(symbol=args.symbol, interval=args.interval)
