import numpy as np
import pandas as pd

def atr_based_tpsl(atr_14, direction, regime_state):
    """
    ATR gives you the market's natural breathing room.
    SL must be wider than 1 ATR or you get stopped by noise.
    TP must be at least 2x ATR or fees eat the edge.
    """
    ATR_MULTIPLIERS = {
        #          SL      TP
        0: (1.2,  2.8),   # crab — tight SL, modest TP (small ranges)
        1: (1.5,  3.5),   # trending — wider SL, bigger TP (let it run)
        2: (2.0,  4.5),   # explosive — widest SL, biggest TP (fat tails)
    }
    
    # Fallback to trending if regime is unknown
    regime = int(regime_state) if pd.notna(regime_state) else 1
    if regime not in ATR_MULTIPLIERS:
        regime = 1
        
    sl_mult, tp_mult = ATR_MULTIPLIERS[regime]
    
    sl = atr_14 * sl_mult
    tp = atr_14 * tp_mult
    
    return tp, sl

def structure_adjusted_tpsl(price, direction, swing_highs, swing_lows, 
                              support_levels, resistance_levels, atr):
    """
    Place SL just beyond the nearest structure level.
    Place TP just before the next structure level.
    ATR is the minimum — structure is the actual target.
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
            sl_price = nearest_support - (atr * 0.3)
            sl_pct = (price - sl_price) / price
        else:
            sl_pct = (atr * 1.2) / price
            
        nearby_resistances = [r for r in resistances if r > price]
        if nearby_resistances:
            nearest_resistance = min(nearby_resistances)
            tp_price = nearest_resistance - (atr * 0.2)
            tp_pct = (tp_price - price) / price
        else:
            tp_pct = (atr * 3.0) / price
            
    else:  # SHORT
        nearby_resistances = [r for r in resistances if r > price]
        if nearby_resistances:
            nearest_resistance = min(nearby_resistances)
            sl_price = nearest_resistance + (atr * 0.3)
            sl_pct = (sl_price - price) / price
        else:
            sl_pct = (atr * 1.2) / price
            
        nearby_supports = [s for s in supports if s < price]
        if nearby_supports:
            nearest_support = max(nearby_supports)
            tp_price = nearest_support + (atr * 0.2)
            tp_pct = (price - tp_price) / price
        else:
            tp_pct = (atr * 3.0) / price
            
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

def compute_tpsl(features, direction, price):
    atr = features.get("atr_14_15m", features.get("current_atr", price * 0.01))
    regime = features.get("regime_state", 1)
    
    # Layer 1: ATR baseline (value in raw price terms)
    tp_atr, sl_atr = atr_based_tpsl(atr, direction, regime)
    
    # Layer 2: Adjust to structure levels (value in percentages)
    # Using fallback to empty lists if features are not available
    tp_pct, sl_pct = structure_adjusted_tpsl(
        price, direction,
        swing_highs=features.get("pivot_highs", []),
        swing_lows=features.get("pivot_lows", []),
        support_levels=features.get("support_levels", []),
        resistance_levels=features.get("resistance_levels", []),
        atr=atr
    )
    
    # Layer 3: R:R gate
    tradeable, rr = rr_gate(tp_pct, sl_pct, min_rr=2.0)
    if not tradeable:
        return None, None, None
        
    return tp_pct, sl_pct, rr

class TrailingExitManager:
    def __init__(self, tp, sl):
        self.initial_tp = tp
        self.initial_sl = sl
        self.max_price = None
        self.min_price = None
        
    def check_exit(self, trade, current_features, current_price):
        """
        Returns (action, reason)
        action: "CLOSE", "REDUCE_50%", or None
        """
        direction = trade["direction"]
        entry_price = trade["entry_price"]
        
        if self.max_price is None:
            self.max_price = current_price
        if self.min_price is None:
            self.min_price = current_price
            
        if current_price > self.max_price:
            self.max_price = current_price
        if current_price < self.min_price:
            self.min_price = current_price
            
        # Re-compute dynamic TP/SL
        tp, sl, _ = compute_tpsl(current_features, direction, entry_price)
        
        # Fallback to initial if compute_tpsl rejects the trade post-entry
        # (We don't exit just because it drops below minimum R:R after entry)
        if tp is None or sl is None:
            tp = self.initial_tp
            sl = self.initial_sl
            
        unrealized_pnl = direction * (current_price - entry_price) / entry_price
        
        # Static TP/SL Hits
        if unrealized_pnl >= tp:
            return "CLOSE", "take_profit"
        if unrealized_pnl <= -sl:
            return "CLOSE", "stop_loss"
            
        # Trailing Logic
        if direction == 1:
            trailing_stop = (self.max_price - entry_price) / entry_price - (sl * 0.8)
            if unrealized_pnl <= trailing_stop and trailing_stop > 0:
                return "CLOSE", "trailing_stop"
        else:
            trailing_stop = (entry_price - self.min_price) / entry_price - (sl * 0.8)
            if unrealized_pnl <= trailing_stop and trailing_stop > 0:
                return "CLOSE", "trailing_stop"
                
        # Regime shift or timeout can be added here if needed
        regime = current_features.get("regime_state", trade["entry_regime"])
        if regime != trade["entry_regime"]:
            return "CLOSE", "regime_shift"
            
        if trade.get("hours_in_trade", 0) >= 24:
            return "CLOSE", "time_stop"
            
        return None, None
