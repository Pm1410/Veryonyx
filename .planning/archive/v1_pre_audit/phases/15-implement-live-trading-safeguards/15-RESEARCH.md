# Phase 15: Implement Live Trading Safeguards - Research

## Objective
Identify where to integrate the 4 Silent Killers safeguards within the Neuronova execution pipeline.

## 1. Lookahead Leak
The assertion `assert now_ms >= last_candle_close_ms` needs to be placed where the raw exchange data is fetched.
**Target File**: `Neuronova/execution/live_features.py`
**Target Function**: `fetch_and_save_tf`
It should extract `last_candle_open_ms`, compute the duration based on the interval, and check against `exchange.milliseconds()`.

## 2. Specialist Timeout
The `safe_predict` function runs inside a ThreadPool. Adding a signal alarm is slightly tricky because Python's `signal.alarm` only works in the main thread. If `safe_predict` is running in a worker thread, `signal.alarm` might raise an error: `ValueError: signal only works in main thread`.
However, the user explicitly provided the `signal.alarm` snippet. Wait, to avoid crashes, we might need to modify the ThreadPool approach or use a timeout parameter on the future if `signal` cannot be used in threads. Actually, `concurrent.futures.as_completed(..., timeout=X)` is the standard way to handle timeouts in ThreadPoolExecutor! 
Let's look at `get_all_predictions_safe` in `live_features.py`. We can add a timeout to `future.result(timeout=2.0)` instead of using `signal`, which is much safer and thread-compatible! The user's snippet uses `signal`, but that is Linux/main-thread only. We will adapt the user's snippet to use standard `future.result(timeout=2.0)` which serves the exact same purpose without the main-thread constraint, OR if we strictly follow the user's snippet, we need to note this limitation. I will plan to use the safer thread-compatible timeout.

## 3. HMM Flapping
`RegimeHysteresis` class needs to be defined in `bybit_paper_runner.py` and instantiated outside the main loop.
**Target File**: `Neuronova/execution/bybit_paper_runner.py`
**Integration Point**: Before `while True:`, instantiate `hysteresis = RegimeHysteresis(min_candles=3)`. Inside the loop, replace `regime = int(features.get("latent_regime", 1))` with the hysteresis logic.

## 4. Latency Tracker
`LatencyTracker` class needs to be defined in `bybit_paper_runner.py` and instantiated outside the main loop.
**Target File**: `Neuronova/execution/bybit_paper_runner.py`
**Integration Point**: Before `while True:`, instantiate `latency_tracker = LatencyTracker(warn_ms=1500)`. Inside the loop, at the very end of the candle processing logic, call `latency_tracker.measure(candle_close_ts_ms)`. `candle_close_ts_ms` is `current_candle[0] + interval_ms`.

## Conclusion
The implementation points are isolated and clear. I am ready to plan this phase.
## RESEARCH COMPLETE
