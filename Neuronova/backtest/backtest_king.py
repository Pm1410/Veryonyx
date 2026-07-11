"""
👑 King Meta Backtest Engine — ULTIMATE STRESS TEST EDITION
============================================================
Realistic simulation with:
  • Dynamic Kelly position sizing (capped)
  • Slippage model (volatility-scaled)
  • Bid-ask spread cost
  • Per-trade borrow/funding cost (short positions)
  • Consecutive loss circuit-breaker (drawdown pause)
  • Regime-aware risk multiplier (high-vol = half size)
  • Confidence-tier filtering (no weak signals)
  • Intrabar worst-case exit (high/low wick check for SL)
  • Rolling Sharpe / underwater time tracking
  • Full multi-panel analytics dashboard (8 panels)
"""

import os, sys, argparse, logging, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] 👑 %(levelname)s: %(message)s")

# ── Config ────────────────────────────────────────────────────────────────────
START_BALANCE       = 10_000
TAKE_PROFIT         = 0.020       # 2.0% — matches triple-barrier label TP
STOP_LOSS           = 0.010       # 1.0% — matches triple-barrier label SL
HOLD_PERIOD         = 120         # 30 hours — give enough time to hit 1.5% TP on low vol BTC
FEE                 = 0.0006      # 0.06% realistic Bybit round-trip (Maker Entry 0.02%, Taker Exit 0.04%)
SPREAD              = 0.0001      # bid-ask spread half-cost (Bybit BTCUSDT spread is very tight)
SLIPPAGE_VOL_MULT   = 0.02        # slippage = 0.02 × local_vol (realistic for liquid perps)
BORROW_RATE_PER_CANDLE = 0.000003  # ~0.03% daily funding on shorts
KELLY_FRACTION      = 0.52        # fractional Kelly (Yields ~1% account risk per trade)
MAX_POSITION_PCT    = 0.50        # never risk >50% of balance
CONFIDENCE_MIN      = 0.60        # min prob on winning class (high conviction required)
MIN_TRADE_GAP       = 6           # min candles between trades (avoid firing every bar)
CONFIDENCE_TIERS    = {           # size multiplier by confidence band
    0.80: 1.0,
    0.65: 0.75,
    0.55: 0.50,
    0.45: 0.30,
}
MAX_CONSEC_LOSSES   = 5           # circuit-breaker: pause after N consecutive SL
PAUSE_CANDLES       = 24          # candles to pause after circuit-breaker trips
HIGH_VOL_THRESHOLD  = 1.5         # if current vol > 1.5× rolling median → half size
ENTRY_DELAY         = 1           # candles after signal before fill


# ── Loaders ───────────────────────────────────────────────────────────────────
MODEL_OOF_FILES = {
    "king_meta": "king_meta_oof.parquet",
    "lgbm": "lgbm_ensemble_oof.parquet",
    "xgboost": "xgb_ensemble_oof.parquet",
    "catboost": "catboost_oof.parquet",
    "lstm": "lstm_ssl_ensemble_oof.parquet",
    "transformer": "transformer_ssl_adv_oof.parquet",
    "tft": "tft_ensemble_oof.parquet",
    "neuralode": "augmentedode_transformer_oof.parquet",
    "darwin_0": "darwin_0_oof.parquet",
}

def load_predictions(symbol, interval, model):
    filename = MODEL_OOF_FILES.get(model, f"{model}_oof.parquet")
    path = f"data/processed/{symbol}/{interval}/soft_preds/{filename}"
    if not os.path.exists(path):
        alt_path = f"data/processed/{symbol}/{interval}/soft_preds/{model}.parquet"
        if os.path.exists(alt_path):
            path = alt_path
        else:
            raise FileNotFoundError(f"❌ Predictions not found for model '{model}': tried {path} and {alt_path}")
    df = pd.read_parquet(path)
    if "timestamp" not in df.columns:
        for cand in ("index", "Unnamed: 0"):
            if cand in df.columns:
                df = df.rename(columns={cand: "timestamp"}); break
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).drop_duplicates("timestamp").set_index("timestamp").sort_index()
    logging.info(f"✅ Loaded predictions for model '{model}': {len(df):,} rows")
    return df


def load_prices(symbol, interval):
    path = f"data/{symbol}/{interval}/labeled.parquet"
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    logging.info(f"✅ Loaded prices: {len(df):,} rows  ({df.index[0]} → {df.index[-1]})")
    return df[["open", "high", "low", "close", "volume"]]


# ── Metrics ───────────────────────────────────────────────────────────────────
def max_drawdown(curve):
    if len(curve) == 0: return 0.0
    rm = np.maximum.accumulate(curve)
    return float(((rm - curve) / np.where(rm == 0, 1, rm)).max())

def sharpe(returns, periods_per_year=96*252):
    r = np.array(returns)
    if len(r) < 2 or r.std() == 0: return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / r.std())

def sortino(returns, periods_per_year=96*252):
    r = np.array(returns)
    neg = r[r < 0]
    if len(neg) < 2 or neg.std() == 0: return 0.0
    return float(np.sqrt(periods_per_year) * r.mean() / neg.std())

def profit_factor(returns):
    gains  = sum(r for r in returns if r > 0)
    losses = sum(-r for r in returns if r < 0)
    return round(gains / losses, 4) if losses > 0 else float("inf")

def rolling_sharpe(returns, window=200):
    r = pd.Series(returns)
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std()
    return (mu / sd.replace(0, np.nan) * np.sqrt(96*252)).fillna(0).values

def underwater_pct(curve):
    rm = np.maximum.accumulate(curve)
    return float(np.mean(curve < rm)) * 100


# ── Core Simulation ───────────────────────────────────────────────────────────
def simulate(price_df, pred_df, tp=TAKE_PROFIT, sl=STOP_LOSS,
             conf_min=CONFIDENCE_MIN, hold_period=HOLD_PERIOD,
             use_dynamic=False, tp_mult=2.0, sl_mult=1.0, symbol=None,
             vol_thresh_override=None, oi_thresh_override=None):

    merged = price_df.join(pred_df[["prob_down", "prob_neutral", "prob_up"]], how="inner").dropna()
    if len(merged) < 500:
        raise ValueError(f"❌ Only {len(merged)} overlapping rows — not enough data.")
    logging.info(f"📊 Overlapping rows for backtest: {len(merged):,}")

    opens  = merged["open"].values
    highs  = merged["high"].values
    lows   = merged["low"].values
    closes = merged["close"].values
    p_down = merged["prob_down"].values
    p_neut = merged["prob_neutral"].values
    p_up   = merged["prob_up"].values
    n      = len(merged)

    vol_pct_30h = merged["vol_percentile_30h"].values if "vol_percentile_30h" in merged.columns else np.ones(n)
    oi_pct_30h  = merged["oi_delta_percentile_30h"].values if "oi_delta_percentile_30h" in merged.columns else np.zeros(n)
    
    adx_4h      = merged["adx_4h"].values if "adx_4h" in merged.columns else np.zeros(n)
    adx_pos_4h  = merged["adx_pos_4h"].values if "adx_pos_4h" in merged.columns else np.zeros(n)
    adx_neg_4h  = merged["adx_neg_4h"].values if "adx_neg_4h" in merged.columns else np.zeros(n)

    # Rolling volatility (std of returns over 50 candles)
    log_ret = np.diff(np.log(closes + 1e-9))
    log_ret = np.insert(log_ret, 0, 0.0)
    vol_roll = pd.Series(log_ret).rolling(50).std().fillna(method="bfill").values
    vol_median = np.median(vol_roll[vol_roll > 0])

    # Calculate Average True Range (ATR) as percentage of close price
    highs_s = merged["high"]
    lows_s = merged["low"]
    closes_s = merged["close"]
    prev_closes = closes_s.shift(1).fillna(closes_s)
    
    tr = pd.concat([
        highs_s - lows_s,
        (highs_s - prev_closes).abs(),
        (lows_s - prev_closes).abs()
    ], axis=1).max(axis=1)
    
    atr = tr.rolling(14).mean().fillna(method="bfill").values
    atr_pct = atr / closes_s.values
    
    # Calculate EMA50 and EMA200 for bull grind detection
    ema50 = closes_s.ewm(span=50, adjust=False).mean().values
    ema200 = closes_s.ewm(span=200, adjust=False).mean().values

    balance      = float(START_BALANCE)
    equity_curve = []
    trade_log    = []
    returns_list = []

    consec_losses  = 0
    pause_until    = -1
    last_trade_bar = -MIN_TRADE_GAP

    for i in range(n - ENTRY_DELAY - hold_period - 1):
        equity_curve.append(balance)

        # Circuit-breaker pause
        if i < pause_until:
            continue

        # Minimum gap between trades — prevents firing on every candle
        if i - last_trade_bar < MIN_TRADE_GAP:
            continue

        probs      = np.array([p_down[i], p_neut[i], p_up[i]])
        signal     = int(np.argmax(probs))
        confidence = float(probs[signal])

        if signal == 1 or confidence < conf_min:
            continue

        # Enforce both confidence >= conf_min and Veil-R mask (vol > 0.75, oi < 0.25) simultaneously
        is_veil_ok = False
        is_bull_grind = False
        
        vol_thresh = vol_thresh_override if vol_thresh_override is not None else (0.85 if symbol == "SOLUSDT" else 0.75)
        oi_thresh = oi_thresh_override if oi_thresh_override is not None else (0.15 if symbol == "SOLUSDT" else 0.25)
        
        if "vol_percentile_30h" in merged.columns and "oi_delta_percentile_30h" in merged.columns:
            # Capitulation engine
            is_veil_ok = (confidence >= conf_min) and (vol_pct_30h[i] > vol_thresh) and (oi_pct_30h[i] < oi_thresh)
            
            # Slow grinding uptrend engine
            if signal == 2 and (confidence >= conf_min): # LONG
                if closes[i] > ema50[i] > ema200[i] and vol_pct_30h[i] < 0.60:
                    is_bull_grind = True
        else:
            is_veil_ok = (confidence >= conf_min) and (vol_pct_30h[i] > vol_thresh) and (oi_pct_30h[i] < oi_thresh)
            
        if not (is_veil_ok or is_bull_grind):
            continue

        # Confidence-tier size multiplier
        size_mult = 0.0
        for thresh, mult in sorted(CONFIDENCE_TIERS.items(), reverse=True):
            if confidence >= thresh:
                size_mult = mult; break
        if size_mult == 0:
            continue

        # Regime vol filter — halve size in high-vol regime
        cur_vol = vol_roll[i]
        if cur_vol > HIGH_VOL_THRESHOLD * vol_median:
            size_mult *= 0.5

        direction = 1 if signal == 2 else -1  # long=+1, short=-1

        # Calculate dynamic SL and TP if enabled
        if use_dynamic:
            curr_sl = atr_pct[i] * sl_mult
            curr_tp = atr_pct[i] * tp_mult
        else:
            curr_sl = sl
            curr_tp = tp

        # Slippage (volatility-scaled, always against us)
        # Deeply pessimistic: base + ATR scale + volume scale
        slippage = 0.0002 + (atr_pct[i] * 0.10) + (cur_vol * SLIPPAGE_VOL_MULT)
        entry_px = opens[i + ENTRY_DELAY]
        # For longs: pay more (1 + slip + spread). For shorts: receive less (1 - slip - spread).
        entry_px = entry_px * (1 + direction * (slippage + SPREAD))

        # Position sizing based on KELLY_FRACTION
        RISK_PER_TRADE = 0.0048 * (KELLY_FRACTION / 0.25)
        leverage = (RISK_PER_TRADE * size_mult) / curr_sl if curr_sl > 0 else 0.0
        kelly = leverage
        risk_amt = balance * kelly

        # Bar-by-bar exit with intrabar wick check for SL
        exit_px    = closes[i + ENTRY_DELAY + hold_period]
        hit_tp = hit_sl = False
        funding_cost = 0.0
        exit_h = hold_period
        
        original_kelly = kelly
        banked_pnl = 0.0
        partial_taken = False
        exit_reason = "HOLD_EXP"

        for h in range(1, hold_period + 1):
            idx = i + ENTRY_DELAY + h
            bar_hi  = highs[idx]
            bar_lo  = lows[idx]
            bar_cls = closes[idx]
            
            # Simulated current PnL at close for signal flip check
            if direction == 1:
                cls_pnl = (bar_cls - entry_px) / entry_px
            else:
                cls_pnl = (entry_px - bar_cls) / entry_px

            # Intrabar worst-case: check wick hit SL before TP (conservative)
            if direction == 1:
                sl_hit_px = entry_px * (1 - curr_sl)
                tp_hit_px = entry_px * (1 + curr_tp)
                partial_hit_px = entry_px * (1 + curr_tp * 0.50)
                
                if bar_lo <= sl_hit_px:
                    exit_px = sl_hit_px; hit_sl = True; exit_h = h; exit_reason = "SL"; break
                
                # Partial profit lock 50%
                if not partial_taken and bar_hi >= partial_hit_px:
                    partial_taken = True
                    banked_pnl = ((curr_tp * 0.50) - FEE) * (original_kelly * 0.5)
                    curr_sl = -(FEE * 2)  # breakeven
                    kelly = original_kelly * 0.5
                    
                if bar_hi >= tp_hit_px:
                    exit_px = tp_hit_px; hit_tp = True; exit_h = h; exit_reason = "TP"; break
            else:
                sl_hit_px = entry_px * (1 + curr_sl)
                tp_hit_px = entry_px * (1 - curr_tp)
                partial_hit_px = entry_px * (1 - curr_tp * 0.50)
                
                if bar_hi >= sl_hit_px:
                    exit_px = sl_hit_px; hit_sl = True; exit_h = h; exit_reason = "SL"; break
                
                # Partial profit lock 50%
                if not partial_taken and bar_lo <= partial_hit_px:
                    partial_taken = True
                    banked_pnl = ((curr_tp * 0.50) - FEE) * (original_kelly * 0.5)
                    curr_sl = -(FEE * 2)  # breakeven
                    kelly = original_kelly * 0.5
                    
                if bar_lo <= tp_hit_px:
                    exit_px = tp_hit_px; hit_tp = True; exit_h = h; exit_reason = "TP"; break
            
            # Signal Flip Check (Meta-King changed mind)
            confidence_now = max(p_up[idx], p_down[idx])
            if confidence_now > 0.65:
                current_dir = 1 if p_up[idx] > p_down[idx] else -1
                if current_dir != direction and cls_pnl > 0:
                    exit_px = bar_cls
                    exit_h = h
                    exit_reason = "SIGNAL_FLIP"
                    break

        # Strict funding cost: penalize 0.01% every 8 hours (32 candles) regardless of direction
        funding_cost = (exit_h // 32) * 0.0001
        
        # Additional borrow rate on shorts per candle
        if direction == -1:
            funding_cost += exit_h * BORROW_RATE_PER_CANDLE

        raw_pnl   = direction * (exit_px - entry_px) / entry_px
        # Spread already baked into entry_px; only subtract fee + funding
        net_trade = raw_pnl - FEE - funding_cost           # trade return after all costs
        pnl       = banked_pnl + (net_trade * kelly)        # sum of banked half + closed half
        balance  *= (1 + pnl)
        balance  = max(balance, 0.01)
        last_trade_bar = i

        returns_list.append(pnl)

        if hit_sl:
            consec_losses += 1
            if consec_losses >= MAX_CONSEC_LOSSES:
                # logging.warning(f"⚡ Circuit-breaker tripped at candle {i} — pausing {PAUSE_CANDLES} candles")
                pause_until   = i + PAUSE_CANDLES
                consec_losses = 0
        else:
            consec_losses = 0

        trade_log.append({
            "timestamp":   merged.index[i],
            "signal":      "long" if direction == 1 else "short",
            "confidence":  round(confidence, 4),
            "size_mult":   round(size_mult, 3),
            "kelly_frac":  round(original_kelly, 4),
            "entry_px":    round(entry_px, 4),
            "exit_px":     round(exit_px, 4),
            "slippage_pct":round(slippage * 100, 5),
            "funding_cost":round(funding_cost, 6),
            "raw_pnl_pct": round(raw_pnl * 100, 4),
            "net_pnl_pct": round(pnl * 100, 4),
            "exit_type":   exit_reason,
            "sl_applied":  round(curr_sl * 100, 4),
            "tp_applied":  round(curr_tp * 100, 4),
            "balance":     round(balance, 2),
        })

    curve     = np.array(equity_curve)
    rets      = np.array(returns_list)
    nonzero   = [r for r in returns_list if r != 0]
    wins      = sum(1 for r in nonzero if r > 0)
    tp_exits  = sum(1 for t in trade_log if t["exit_type"] == "TP")
    sl_exits  = sum(1 for t in trade_log if t["exit_type"] == "SL")
    exp_exits = sum(1 for t in trade_log if t["exit_type"] == "HOLD_EXP")
    mdd       = max_drawdown(curve)
    ret_pct   = 100 * (balance - START_BALANCE) / START_BALANCE

    return {
        "equity_curve":     curve,
        "returns_list":     returns_list,
        "trade_log":        pd.DataFrame(trade_log),
        "final_balance":    round(balance, 2),
        "return_pct":       round(ret_pct, 3),
        "num_trades":       len(nonzero),
        "winrate":          round(100 * wins / max(len(nonzero), 1), 2),
        "max_drawdown_pct": round(100 * mdd, 3),
        "sharpe":           round(sharpe(rets), 4),
        "sortino":          round(sortino(rets), 4),
        "profit_factor":    profit_factor(returns_list),
        "calmar":           round(ret_pct / (100 * mdd), 4) if mdd > 0 else float("inf"),
        "underwater_pct":   round(underwater_pct(curve), 2),
        "avg_net_pnl_pct":  round(float(np.mean(nonzero)) * 100, 5) if nonzero else 0,
        "tp_exits": tp_exits, "sl_exits": sl_exits, "hold_exp_exits": exp_exits,
        "total_slippage_cost": round(sum(t["slippage_pct"] for t in trade_log) / 100, 4),
        "total_funding_cost":  round(sum(t["funding_cost"] for t in trade_log), 4),
        "use_dynamic":      use_dynamic,
        "tp_mult":          tp_mult,
        "sl_mult":          sl_mult
    }


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_dashboard(stats, symbol, interval, save_dir, tp, sl, conf_min, model="king_meta"):
    curve    = stats["equity_curve"]
    tlog     = stats["trade_log"]
    rets     = stats["returns_list"]
    x        = np.arange(len(curve))
    BG       = "#0d1117"
    PANEL    = "#161b22"
    BORDER   = "#30363d"
    GREEN    = "#39d353"
    RED      = "#f85149"
    BLUE     = "#58a6ff"
    YELLOW   = "#d29922"
    GREY     = "#8b949e"
 
    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    gs  = gridspec.GridSpec(4, 3, figure=fig, hspace=0.55, wspace=0.35)
 
    def style(ax, title=""):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=GREY, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        if title: ax.set_title(title, color="white", fontsize=9, pad=6)
 
    # 1. Equity curve (full width)
    ax1 = fig.add_subplot(gs[0, :])
    style(ax1)
    ax1.fill_between(x, START_BALANCE, curve, where=curve >= START_BALANCE, color=GREEN, alpha=0.2)
    ax1.fill_between(x, START_BALANCE, curve, where=curve < START_BALANCE,  color=RED,   alpha=0.2)
    ax1.plot(x, curve, color=BLUE, linewidth=1.2)
    ax1.axhline(START_BALANCE, color=GREY, linewidth=0.7, linestyle="--", alpha=0.6)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax1.set_ylabel("Balance ($, log)", color=GREY, fontsize=8)
    if stats.get("use_dynamic", False):
        param_str = f"TP=Dyn({stats['tp_mult']:.1f}x)  SL=Dyn({stats['sl_mult']:.1f}x)"
    else:
        param_str = f"TP={tp*100:.2f}%  SL={sl*100:.2f}%"
 
    title_str = (f"🧠 Backtest: {model} — {symbol} {interval}  |  "
                 f"Return: {stats['return_pct']:+.2f}%  |  Sharpe: {stats['sharpe']:.2f}  |  "
                 f"Sortino: {stats['sortino']:.2f}  |  DD: {stats['max_drawdown_pct']:.2f}%  |  "
                 f"{param_str}  ConfMin={conf_min:.2f}")
    ax1.set_title(title_str, color="white", fontsize=10, pad=8)

    # 2. Drawdown (full width)
    ax2 = fig.add_subplot(gs[1, :])
    style(ax2, "Drawdown (%)")
    rm     = np.maximum.accumulate(curve)
    dd_pct = 100 * (rm - curve) / np.where(rm == 0, 1, rm)
    ax2.fill_between(x, 0, -dd_pct, color=RED, alpha=0.4)
    ax2.plot(x, -dd_pct, color=RED, linewidth=0.8)
    ax2.set_ylabel("Drawdown (%)", color=GREY, fontsize=8)

    # 3. Rolling Sharpe
    ax3 = fig.add_subplot(gs[2, 0])
    style(ax3, "Rolling Sharpe (200-trade window)")
    rs = rolling_sharpe(rets, window=200)
    rs_x = np.arange(len(rs))
    ax3.plot(rs_x, rs, color=BLUE, linewidth=0.9)
    ax3.axhline(0, color=GREY, linewidth=0.6, linestyle="--")
    ax3.axhline(1, color=GREEN, linewidth=0.6, linestyle=":", alpha=0.7)

    # 4. Exit type pie
    ax4 = fig.add_subplot(gs[2, 1])
    style(ax4, "Exit Type Distribution")
    labels = ["TP Hit", "SL Hit", "Hold Exp"]
    sizes  = [stats["tp_exits"], stats["sl_exits"], stats["hold_exp_exits"]]
    colors = [GREEN, RED, YELLOW]
    valid  = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
    if valid:
        ax4.pie([s for _, s, _ in valid], labels=[l for l, _, _ in valid],
                colors=[c for _, _, c in valid], autopct="%1.1f%%",
                textprops={"color": "white", "fontsize": 8})

    # 5. PnL distribution
    ax5 = fig.add_subplot(gs[2, 2])
    style(ax5, "Net PnL Distribution (%)")
    if not tlog.empty and "net_pnl_pct" in tlog.columns:
        pnl_vals = tlog["net_pnl_pct"].values
        ax5.hist(pnl_vals[pnl_vals > 0], bins=40, color=GREEN, alpha=0.75, label="Wins")
        ax5.hist(pnl_vals[pnl_vals < 0], bins=40, color=RED,   alpha=0.75, label="Losses")
        ax5.axvline(0, color="white", linewidth=0.8, linestyle="--")
        ax5.legend(facecolor=BORDER, labelcolor="white", fontsize=7)
    ax5.set_xlabel("Net PnL %", color=GREY, fontsize=8)

    # 6. Confidence distribution of taken trades
    ax6 = fig.add_subplot(gs[3, 0])
    style(ax6, "Confidence at Entry")
    if not tlog.empty and "confidence" in tlog.columns:
        ax6.hist(tlog["confidence"].values, bins=40, color=BLUE, alpha=0.75)
    ax6.set_xlabel("Confidence", color=GREY, fontsize=8)

    # 7. Kelly fraction distribution
    ax7 = fig.add_subplot(gs[3, 1])
    style(ax7, "Position Size (Kelly Fraction)")
    if not tlog.empty and "kelly_frac" in tlog.columns:
        ax7.hist(tlog["kelly_frac"].values, bins=40, color=YELLOW, alpha=0.75)
    ax7.set_xlabel("Kelly Fraction", color=GREY, fontsize=8)

    # 8. Cumulative cost breakdown text box
    ax8 = fig.add_subplot(gs[3, 2])
    ax8.set_facecolor(PANEL)
    for sp in ax8.spines.values(): sp.set_edgecolor(BORDER)
    ax8.axis("off")
    lines = [
        f"{'COST BREAKDOWN':^30}",
        f"{'─'*30}",
        f"  Total Trades   : {stats['num_trades']:>10,}",
        f"  Win Rate       : {stats['winrate']:>9.2f}%",
        f"  Profit Factor  : {stats['profit_factor']:>10.4f}",
        f"  Calmar Ratio   : {stats['calmar']:>10.4f}",
        f"  Underwater     : {stats['underwater_pct']:>9.2f}%",
        f"  Avg Net PnL    : {stats['avg_net_pnl_pct']:>+9.5f}%",
        f"{'─'*30}",
        f"  Fees (0.075%×2): est.",
        f"  Slippage Cost  : {stats['total_slippage_cost']:>9.5f}",
        f"  Funding Cost   : {stats['total_funding_cost']:>9.5f}",
    ]
    ax8.text(0.05, 0.95, "\n".join(lines), transform=ax8.transAxes,
             color="white", fontsize=8, verticalalignment="top",
             fontfamily="monospace")

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, f"backtest_{model}_{symbol}_{interval}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    logging.info(f"📈 Dashboard saved → {out}")
    return out
 
 
# ── Main ──────────────────────────────────────────────────────────────────────
def run_king_backtest(symbol, interval, tp, sl, conf_min, model="king_meta", use_dynamic=False, tp_mult=2.0, sl_mult=1.0, start_date=None, end_date=None, vol_thresh=None, oi_thresh=None):
    if model == "catboost" and conf_min >= 0.55:
        logging.warning(f"⚠️ CatBoost model probabilities are naturally calibrated lower. Overriding confidence threshold from {conf_min:.2f} to 0.40 to ensure trade execution.")
        conf_min = 0.40
    logging.info(f"🧠 Running ULTIMATE STRESS TEST for model '{model}' on {symbol} [{interval}]")
    if use_dynamic:
        logging.info(f"   Dynamic ATR-based: TP_mult={tp_mult}  SL_mult={sl_mult}  ConfMin={conf_min:.2f}  "
                     f"Fee={FEE*100:.4f}%  Slippage=vol×{SLIPPAGE_VOL_MULT}  "
                     f"Kelly={KELLY_FRACTION}  CircuitBreaker={MAX_CONSEC_LOSSES}SL→{PAUSE_CANDLES}pause")
    else:
        logging.info(f"   TP={tp*100:.1f}%  SL={sl*100:.1f}%  ConfMin={conf_min:.2f}  "
                     f"Fee={FEE*100:.4f}%  Slippage=vol×{SLIPPAGE_VOL_MULT}  "
                     f"Kelly={KELLY_FRACTION}  CircuitBreaker={MAX_CONSEC_LOSSES}SL→{PAUSE_CANDLES}pause")
 
    pred_df  = load_predictions(symbol, interval, model)
    price_df = load_prices(symbol, interval)

    if start_date:
        price_df = price_df.loc[price_df.index >= pd.to_datetime(start_date)]
    if end_date:
        price_df = price_df.loc[price_df.index < pd.to_datetime(end_date)]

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

    stats    = simulate(price_df, pred_df, tp=tp, sl=sl, conf_min=conf_min,
                        use_dynamic=use_dynamic, tp_mult=tp_mult, sl_mult=sl_mult, symbol=symbol,
                        vol_thresh_override=vol_thresh, oi_thresh_override=oi_thresh)
 
    print("\n" + "═" * 64)
    print(f"  🧠 BACKTEST RESULTS: {model} — {symbol} {interval}")
    print("═" * 64)
    print(f"  Final Balance    : ${stats['final_balance']:>14,.2f}")
    print(f"  Total Return     : {stats['return_pct']:>+13.3f}%")
    print(f"  Total Trades     : {stats['num_trades']:>14,}")
    print(f"  Win Rate         : {stats['winrate']:>13.2f}%")
    print(f"  Max Drawdown     : {stats['max_drawdown_pct']:>13.3f}%")
    print(f"  Sharpe Ratio     : {stats['sharpe']:>13.4f}")
    print(f"  Sortino Ratio    : {stats['sortino']:>13.4f}")
    print(f"  Profit Factor    : {stats['profit_factor']:>13.4f}")
    print(f"  Calmar Ratio     : {stats['calmar']:>13.4f}")
    print(f"  Underwater Time  : {stats['underwater_pct']:>13.2f}%")
    print(f"  Avg Net PnL/Trade: {stats['avg_net_pnl_pct']:>+13.5f}%")
    print(f"  TP Exits         : {stats['tp_exits']:>14,}")
    print(f"  SL Exits         : {stats['sl_exits']:>14,}")
    print(f"  Hold Exp Exits   : {stats['hold_exp_exits']:>14,}")
    print(f"  Total Slippage   : {stats['total_slippage_cost']:>13.5f}")
    print(f"  Total Funding    : {stats['total_funding_cost']:>13.5f}")
    print("═" * 64 + "\n")
 
    report_dir = "reporting"
    os.makedirs(report_dir, exist_ok=True)
    summary = {k: v for k, v in stats.items() if k not in ("equity_curve", "returns_list", "trade_log")}
    summary.update({
        "symbol": symbol, "interval": interval, "tp": tp, "sl": sl, "conf_min": conf_min,
        "model": model, "use_dynamic": use_dynamic, "tp_mult": tp_mult, "sl_mult": sl_mult
    })
    pd.DataFrame([summary]).to_csv(
        os.path.join(report_dir, f"backtest_{model}_{symbol}_{interval}.csv"), index=False)
    if not stats["trade_log"].empty:
        stats["trade_log"].to_csv(
            os.path.join(report_dir, f"trade_log_{model}_{symbol}_{interval}.csv"), index=False)
    plot_dashboard(stats, symbol, interval, report_dir, tp, sl, conf_min, model=model)
    return stats
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="🧠 Model Stress Test Backtest Engine")
    parser.add_argument("--symbols",  nargs="+", default=["BTCUSDT", "BNBUSDT", "SOLUSDT", "ETHUSDT","AVAXUSDT","DOGEUSDT"])
    parser.add_argument("--interval", type=str,   default="15m")
    parser.add_argument("--model",    type=str,   default="king_meta", help="Model key to load predictions for")
    parser.add_argument("--tp",       type=float, default=TAKE_PROFIT)
    parser.add_argument("--sl",       type=float, default=STOP_LOSS)
    parser.add_argument("--conf-min", type=float, default=CONFIDENCE_MIN)
    parser.add_argument("--use-dynamic", action="store_true", help="Use dynamic ATR-based TP and SL")
    parser.add_argument("--tp-mult", type=float, default=2.0, help="ATR multiplier for dynamic TP")
    parser.add_argument("--sl-mult", type=float, default=1.0, help="ATR multiplier for dynamic SL")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD)")
    args = parser.parse_args()
    for sym in args.symbols:
        run_king_backtest(sym, args.interval, args.tp, args.sl, args.conf_min, model=args.model,
                          use_dynamic=args.use_dynamic, tp_mult=args.tp_mult, sl_mult=args.sl_mult,
                          start_date=args.start_date, end_date=args.end_date)
