# Phase 15: Implement Live Trading Safeguards

The following reference implementations were provided for the 4 Silent Killers of Live Trading. These should be implemented into the codebase during this phase.

## 1. Lookahead Leak — Add This Assert

```python
def build_live_feature_row(exchange, symbol, interval="15m"):
    raw = exchange.fetch_ohlcv(symbol, interval, limit=201)
    
    # CRITICAL: Verify the last candle is actually closed
    # Bybit timestamp is candle OPEN time
    last_candle_open_ms = raw[-1][0]
    candle_duration_ms = 15 * 60 * 1000
    last_candle_close_ms = last_candle_open_ms + candle_duration_ms
    now_ms = exchange.milliseconds()
    
    assert now_ms >= last_candle_close_ms, \
        f"Fetched unclosed candle! Now: {now_ms}, Close: {last_candle_close_ms}"
    
    # Use raw[:-1] to exclude the currently-forming candle
    # raw[-1] is the last CLOSED candle (confirmed by assert above)
    df = pd.DataFrame(raw[:-1], columns=["timestamp","open","high","low","close","volume"])
```

---

## 2. Specialist Timeout — Add to safe_predict

```python
import signal

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Specialist timed out")

def safe_predict(model_fn, model_name="unknown", timeout_sec=2):
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(timeout_sec)
    try:
        result = model_fn()
        signal.alarm(0)  # cancel alarm
        if abs(result.sum() - 1.0) > 0.05:
            raise ValueError(f"Probs don't sum to 1: {result.sum()}")
        return result, True
    except (TimeoutError, Exception) as e:
        signal.alarm(0)
        print(f"⚠️ {model_name} failed ({type(e).__name__}): {e}. Imputing neutral.")
        return np.array([0.33, 0.34, 0.33]), False
```

---

## 3. HMM Flapping — Hysteresis Buffer

```python
from collections import deque

class RegimeHysteresis:
    """
    Regime only officially changes after N consecutive 
    candles in the new state. Prevents whipsaw exits.
    """
    def __init__(self, min_candles=3):
        self.min_candles = min_candles
        self.confirmed_regime = 1      # last stable regime
        self.candidate_regime = None
        self.candidate_count = 0
    
    def update(self, raw_regime):
        if raw_regime == self.confirmed_regime:
            # Back to confirmed regime, reset candidate
            self.candidate_regime = None
            self.candidate_count = 0
            return self.confirmed_regime
        
        if raw_regime == self.candidate_regime:
            self.candidate_count += 1
        else:
            # New candidate
            self.candidate_regime = raw_regime
            self.candidate_count = 1
        
        if self.candidate_count >= self.min_candles:
            # Regime change confirmed
            old = self.confirmed_regime
            self.confirmed_regime = self.candidate_regime
            self.candidate_regime = None
            self.candidate_count = 0
            print(f"✅ Regime confirmed: {old} → {self.confirmed_regime} (after {self.min_candles} candles)")
        
        return self.confirmed_regime  # return stable regime, not raw

# Usage in main loop:
hysteresis = RegimeHysteresis(min_candles=3)

# Each candle:
raw_regime = int(features["latent_regime"])
stable_regime = hysteresis.update(raw_regime)
# Use stable_regime for ALL decisions, not raw_regime
```

---

## 4. Latency Tracker — Add to Main Loop

```python
import time

class LatencyTracker:
    def __init__(self, warn_ms=1500):
        self.warn_ms = warn_ms
        self.history = deque(maxlen=100)
    
    def measure(self, candle_close_ts_ms):
        order_sent_ms = int(time.time() * 1000)
        latency_ms = order_sent_ms - candle_close_ts_ms
        self.history.append(latency_ms)
        
        status = "✅" if latency_ms < self.warn_ms else "🚨"
        print(f"{status} Latency: {latency_ms}ms (avg: {self.avg:.0f}ms, p95: {self.p95:.0f}ms)")
        
        if latency_ms > self.warn_ms:
            print(f"⚠️ Latency exceeded {self.warn_ms}ms threshold!")
        
        return latency_ms
    
    @property
    def avg(self):
        return np.mean(self.history) if self.history else 0
    
    @property
    def p95(self):
        return np.percentile(self.history, 95) if len(self.history) >= 20 else 0

# In main loop:
latency_tracker = LatencyTracker(warn_ms=1500)

def on_candle_close(candle_close_ts_ms):
    t_start = time.time()
    
    features = build_live_feature_row(...)        # ~2-3s
    predictions = get_all_predictions_safe(...)   # ~300ms
    signal = meta_king.predict(...)               # ~5ms
    
    if should_trade(signal):
        place_order(...)
    
    latency_tracker.measure(candle_close_ts_ms)
```

## Monitoring Checklist for Week 1-2

- [ ] No unclosed candle asserts firing
- [ ] Specialist failure rate < 10% per candle
- [ ] Regime staying stable for 3+ candles before flipping
- [ ] End-to-end latency consistently < 1500ms
- [ ] Exit reason distribution roughly matching backtest:
    stop_loss:    ~38%  (81/211 in backtest)
    take_profit:  ~23%  (48/211)
    time_stop:    ~16%  (33/211)
    trailing_stop: ~21% (45/211)
- [ ] Live PF tracking within 20% of backtest PF (1.22)
