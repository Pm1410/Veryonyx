import numpy as np
import pandas as pd
import os
import json

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

# ── Per-symbol config loader ────────────────────────────────────────────────
_TPSL_CONFIG_CACHE = {}   # symbol_interval → config dict

def _load_tpsl_config(symbol: str = None, interval: str = "15m") -> dict:
    """
    Load the per-symbol optimized TP/SL config from:
      Neuronova/config/tpsl_configs/{SYMBOL}_{interval}.json
    Falls back to safe defaults if file not found.
    """
    cache_key = f"{symbol}_{interval}"
    if cache_key in _TPSL_CONFIG_CACHE:
        return _TPSL_CONFIG_CACHE[cache_key]

    if symbol:
        cfg_path = os.path.join(
            PROJECT_ROOT, "Neuronova", "config", "tpsl_configs",
            f"{symbol}_{interval}.json"
        )
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
            _TPSL_CONFIG_CACHE[cache_key] = cfg
            return cfg

    # Fallback defaults (no per-symbol config available)
    _TPSL_CONFIG_CACHE[cache_key] = None
    return None


def _get_multipliers(symbol: str = None, interval: str = "15m") -> dict:
    """
    Return {regime_id: (sl_mult, tp_mult)} — per-symbol if available, else defaults.
    """
    cfg = _load_tpsl_config(symbol, interval)
    if cfg and "atr_multipliers" in cfg:
        m = cfg["atr_multipliers"]
        return {
            0: (m["bearish"]["sl"], m["bearish"]["tp"]),
            1: (m["neutral"]["sl"], m["neutral"]["tp"]),
            2: (m["bullish"]["sl"], m["bullish"]["tp"]),
        }
    # Hardcoded safe defaults (before any optimization run)
    return {
        0: (0.8,  1.8),   # Bearish
        1: (1.8,  4.5),   # Neutral
        2: (0.8,  2.0),   # Bullish
    }


def _get_trailing_params(symbol: str = None, interval: str = "15m") -> tuple:
    """Return (trail_activation_fraction, trail_floor_fraction)."""
    cfg = _load_tpsl_config(symbol, interval)
    if cfg and "trailing" in cfg:
        return cfg["trailing"]["activation_fraction"], cfg["trailing"]["floor_fraction"]
    return 0.60, 0.30   # defaults from BTCUSDT optimization


def atr_based_tpsl(atr_14, direction, regime_state, symbol: str = None, interval: str = "15m"):
    """
    ATR gives you the market's natural breathing room.
    SL must be wider than 1 ATR or you get stopped by noise.
    TP must be at least 2x ATR or fees eat the edge.

    Multipliers loaded from per-symbol JSON config if available,
    otherwise falls back to defaults (optimized on BTCUSDT 15m).
    """
    ATR_MULTIPLIERS = _get_multipliers(symbol, interval)
    
    # Fallback to trending if regime is unknown
    regime = int(regime_state) if pd.notna(regime_state) else 1
    if regime not in ATR_MULTIPLIERS:
        regime = 1
        
    sl_mult, tp_mult = ATR_MULTIPLIERS[regime]
    
    sl = atr_14 * sl_mult
    tp = atr_14 * tp_mult
    
    return tp, sl

def structure_adjusted_tpsl(price, direction, swing_highs, swing_lows, 
                              support_levels, resistance_levels, tp_atr, sl_atr):
    """
    Place SL just beyond the nearest structure level.
    Place TP just before the next structure level.
    Uses tp_atr and sl_atr as baseline.
    """
    # Safe parse of levels
    def _parse_levels(levels):
        if isinstance(levels, str):
            try:
                import json
                return json.loads(levels)
            except:
                return []
        elif isinstance(levels, (list, tuple, np.ndarray)):
            return list(levels)
        elif pd.isna(levels):
            return []
        return []

    # Sometimes features come as comma separated strings or arrays
    # Assuming they are properly parsed. If they are scalars, they might be recent levels
    if isinstance(support_levels, (float, int)):
        support_levels = [support_levels]
    if isinstance(resistance_levels, (float, int)):
        resistance_levels = [resistance_levels]
        
    supports = _parse_levels(support_levels)
    resistances = _parse_levels(resistance_levels)
    
    if direction == 1:  # LONG
        nearby_supports = [s for s in supports if s < price]
        if nearby_supports:
            nearest_support = max(nearby_supports)
            # Ensure we give it AT LEAST sl_atr room
            sl_price = min(nearest_support - (sl_atr * 0.2), price - sl_atr)
            sl_pct = (price - sl_price) / price
        else:
            sl_pct = sl_atr / price
            
        nearby_resistances = [r for r in resistances if r > price]
        if nearby_resistances:
            nearest_resistance = min(nearby_resistances)
            # TP must be at least tp_atr
            tp_price = max(nearest_resistance - (tp_atr * 0.2), price + tp_atr)
            tp_pct = (tp_price - price) / price
        else:
            tp_pct = tp_atr / price
            
    else:  # SHORT
        nearby_resistances = [r for r in resistances if r > price]
        if nearby_resistances:
            nearest_resistance = min(nearby_resistances)
            sl_price = max(nearest_resistance + (sl_atr * 0.2), price + sl_atr)
            sl_pct = (sl_price - price) / price
        else:
            sl_pct = sl_atr / price
            
        nearby_supports = [s for s in supports if s < price]
        if nearby_supports:
            nearest_support = max(nearby_supports)
            tp_price = min(nearest_support + (tp_atr * 0.2), price - tp_atr)
            tp_pct = (price - tp_price) / price
        else:
            tp_pct = tp_atr / price
            
    # Return raw pct differences, ensuring they are positive
    return abs(tp_pct), abs(sl_pct)

def rr_gate(tp_pct, sl_pct, min_rr=2.0, fee_per_side=0.00075):
    """
    Minimum R:R after fees.
    If the trade doesn't clear this, skip it regardless of confidence.
    """
    effective_tp = tp_pct - (fee_per_side * 2)
    effective_sl = sl_pct + (fee_per_side * 2)
    
    if effective_sl <= 0:
        return False, 0.0
        
    rr = effective_tp / effective_sl
    
    if rr < min_rr:
        return False, rr
        
    return True, rr

def compute_tpsl(features, direction, price, symbol: str = None, interval: str = "15m"):
    # Try different possible ATR column names or keys
    atr = features.get("atr_14")
    if atr is None or pd.isna(atr):
        atr = features.get("atr_14_15m")
    if atr is None or pd.isna(atr):
        atr = features.get("current_atr")
    if atr is None or pd.isna(atr):
        atr = price * 0.01
    regime = features.get("latent_regime", 1)
    
    # Layer 1: ATR baseline — per-symbol if config available
    tp_atr, sl_atr = atr_based_tpsl(atr, direction, regime, symbol=symbol, interval=interval)
    
    # Layer 2: Adjust to structure levels (value in percentages)
    tp_pct, sl_pct = structure_adjusted_tpsl(
        price, direction,
        swing_highs=features.get("pivot_highs", []),
        swing_lows=features.get("pivot_lows", []),
        support_levels=features.get("support_levels", []),
        resistance_levels=features.get("resistance_levels", []),
        tp_atr=tp_atr,
        sl_atr=sl_atr
    )
    
    # Layer 3: R:R gate
    tradeable, rr = rr_gate(tp_pct, sl_pct, min_rr=2.0)
    if not tradeable:
        return None, None, None
        
    return tp_pct, sl_pct, rr

class TrailingExitManager:
    def __init__(self, tp, sl, symbol: str = None, interval: str = "15m"):
        self.tp = tp
        self.sl = sl
        self.peak_pnl = 0.0          # track highest PnL seen
        self.trailing_activated = False
        # Load per-symbol trailing params
        self.trail_activation_frac, self.trail_floor_frac = _get_trailing_params(symbol, interval)

    def to_dict(self):
        return {
            "tp": self.tp,
            "sl": self.sl,
            "peak_pnl": self.peak_pnl,
            "trailing_activated": self.trailing_activated,
            "trail_activation_frac": self.trail_activation_frac,
            "trail_floor_frac":      self.trail_floor_frac,
        }

    @classmethod
    def from_dict(cls, data):
        manager = cls(data["tp"], data["sl"])
        manager.peak_pnl           = data.get("peak_pnl", 0.0)
        manager.trailing_activated = data.get("trailing_activated", False)
        # Restore persisted trailing params (or keep defaults from config loader)
        if "trail_activation_frac" in data:
            manager.trail_activation_frac = data["trail_activation_frac"]
        if "trail_floor_frac" in data:
            manager.trail_floor_frac = data["trail_floor_frac"]
        return manager
    
    def check_exit(self, trade, current_features, current_price):
        pnl = (current_price - trade["entry_price"]) / trade["entry_price"]
        pnl *= trade["direction"]
        
        # Update peak
        if pnl > self.peak_pnl:
            self.peak_pnl = pnl
        
        hours = trade["hours_in_trade"]
        regime_now = int(current_features.get("latent_regime", 1))
        
        # --- HARD EXITS (never change these) ---
        
        # 1. Take profit — let it run to the full target
        if pnl >= self.tp:
            return "CLOSE", "take_profit"
        
        # 2. Stop loss
        if pnl <= -self.sl:
            return "CLOSE", "stop_loss"
        
        # --- SOFT EXITS (these needed fixing) ---
        
        # 3. Trailing stop — activated after a % of TP is reached (per-symbol config)
        trailing_activation_threshold = self.tp * self.trail_activation_frac
        
        if self.peak_pnl >= trailing_activation_threshold:
            self.trailing_activated = True
        
        if self.trailing_activated:
            # Trail at floor% of peak PnL (per-symbol config)
            trail_floor = self.peak_pnl * self.trail_floor_frac
            if pnl < trail_floor:
                return "CLOSE", "trailing_stop"
        
        # 4. Regime flip — only exit if actually in profit
        if regime_now != trade.get("regime", 1):
            if pnl > self.sl * 0.5:   # at least cover half the SL risk
                return "CLOSE", "regime_flip"
        
        # 5. Time stop — extend to 32 hours, only exit if going nowhere
        #    99 trades hitting 24h limit means TP needs more time
        if hours > 32 and abs(pnl) < self.sl * 0.3:
            return "CLOSE", "time_stop"
        
        # 6. Signal flip exit — Meta-King changed its mind
        confidence_now = max(
            current_features.get("prob_up", 0.33),
            current_features.get("prob_down", 0.33)
        )
        if confidence_now > 0.65:
            current_dir = 1 if current_features.get("prob_up", 0) > current_features.get("prob_down", 0) else -1
            if current_dir != trade["direction"] and pnl > 0:
                return "CLOSE", "signal_flip"
        
        return "HOLD", None
