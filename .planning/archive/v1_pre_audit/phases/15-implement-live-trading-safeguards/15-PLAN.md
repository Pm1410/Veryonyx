---
phase: 15
wave: 1
depends_on: []
files_modified:
  - Neuronova/execution/live_features.py
  - Neuronova/execution/bybit_paper_runner.py
autonomous: true
---

# Phase 15: Implement Live Trading Safeguards

## Goal
Implement the 4 Silent Killers safeguards into the execution pipeline to ensure robust live trading.

## Tasks

<task>
  <description>Add Lookahead Leak Assertion to live_features.py</description>
  <read_first>
    - Neuronova/execution/live_features.py
  </read_first>
  <action>
    In `Neuronova/execution/live_features.py`, inside `fetch_and_save_tf` function, after `raw = exchange.fetch_ohlcv(...)`:
    1. Parse the `interval` to milliseconds (e.g., `15m` -> `15 * 60 * 1000`, `1h` -> `60 * 60 * 1000`, `4h` -> `4 * 60 * 60 * 1000`, `1d` -> `24 * 60 * 60 * 1000`).
    2. Extract `last_candle_open_ms = raw[-1][0]`.
    3. Calculate `last_candle_close_ms = last_candle_open_ms + interval_ms`.
    4. Fetch `now_ms = exchange.milliseconds()`.
    5. Add: `assert now_ms >= last_candle_close_ms, f"Fetched unclosed candle! Now: {now_ms}, Close: {last_candle_close_ms}"`
  </action>
  <acceptance_criteria>
    - `grep -q "assert now_ms >= last_candle_close_ms" Neuronova/execution/live_features.py` returns 0
    - The interval parsing handles 15m, 1h, 4h, and 1d correctly.
  </acceptance_criteria>
</task>

<task>
  <description>Implement Specialist Timeout in live_features.py</description>
  <read_first>
    - Neuronova/execution/live_features.py
  </read_first>
  <action>
    In `Neuronova/execution/live_features.py`:
    1. The `safe_predict` is called via `ThreadPoolExecutor` in `get_all_predictions_safe`.
    2. Update `get_all_predictions_safe` to use `timeout=2.0` on `future.result()` instead of `signal.alarm`, because `signal` throws errors in worker threads on some systems.
    3. Modify the block:
       ```python
       try:
           pred, success = future.result(timeout=2.0)
       except concurrent.futures.TimeoutError:
           print(f"⚠️  Specialist {name} timed out (>2s). Imputing neutral.")
           pred = np.array([0.33, 0.34, 0.33])
           success = False
       except Exception as e:
           ...
       ```
    4. Add `import concurrent.futures` at the top if not present.
  </action>
  <acceptance_criteria>
    - `grep -q "future.result(timeout=2.0)" Neuronova/execution/live_features.py` returns 0
    - `grep -q "concurrent.futures.TimeoutError" Neuronova/execution/live_features.py` returns 0
  </acceptance_criteria>
</task>

<task>
  <description>Implement RegimeHysteresis and LatencyTracker in bybit_paper_runner.py</description>
  <read_first>
    - Neuronova/execution/bybit_paper_runner.py
  </read_first>
  <action>
    In `Neuronova/execution/bybit_paper_runner.py`:
    1. Import `deque` from `collections`.
    2. Add the `RegimeHysteresis` class at the module level.
    3. Add the `LatencyTracker` class at the module level.
    4. Inside `run_paper_trading`, before the `while True:` loop, instantiate:
       `hysteresis = RegimeHysteresis(min_candles=3)`
       `latency_tracker = LatencyTracker(warn_ms=1500)`
    5. Inside the `while True:` loop, replace:
       `regime = int(features.get("latent_regime", 1))`
       with:
       `raw_regime = int(features.get("latent_regime", 1))`
       `regime = hysteresis.update(raw_regime)`
    6. At the very end of the `while True:` loop (after the iteration completes processing), add:
       `latency_tracker.measure(current_candle[0] + 15 * 60 * 1000)` # Assuming 15m interval for the base loop.
  </action>
  <acceptance_criteria>
    - `grep -q "class RegimeHysteresis:" Neuronova/execution/bybit_paper_runner.py` returns 0
    - `grep -q "class LatencyTracker:" Neuronova/execution/bybit_paper_runner.py` returns 0
    - `grep -q "latency_tracker.measure" Neuronova/execution/bybit_paper_runner.py` returns 0
  </acceptance_criteria>
</task>

## Verification
- Run `python Neuronova/execution/bybit_paper_runner.py` in test mode or dry run to ensure no syntax errors.
- Ensure the `assert` triggers if the time is simulated to be before candle close.
