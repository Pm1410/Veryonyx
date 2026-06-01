"""
server.py — FastAPI backend for Neuronova Command Dashboard.

Provides:
  - REST endpoints for state, trades, KPIs, and process control
  - WebSocket endpoint that pushes live state every 2 seconds
  - Static file serving for the dashboard frontend

Launch:
  cd /path/to/Veryonyx
  uvicorn dashboard.server:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
import os
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Set, Optional
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from dashboard.process_manager import ProcessManager, SPECIALIST_SCRIPTS
from dashboard.state_reader import (
    SYMBOLS,
    get_active_position,
    get_all_state,
    get_equity_curve,
    get_kpis,
    get_monthly_trades,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ── Globals ─────────────────────────────────────────────────────────────────────

process_manager = ProcessManager()
active_websockets: Set[WebSocket] = set()
background_tasks = set()

# Per-channel log indices for incremental WS streaming
_log_client_indices: dict = {}  # ws_id -> {channel: idx}


# ── Lifespan (background tasks) ──────────────────────────────────────────────────

def _task_done_callback(task: asyncio.Task):
    try:
        background_tasks.discard(task)
        if task.cancelled():
            print(f"[DEBUG] Task cancelled: {task.get_name()}", flush=True)
        else:
            exc = task.exception()
            if exc:
                print(f"[ERROR] Task {task.get_name()} failed with exception: {exc}", flush=True)
                import traceback
                traceback.print_exception(type(exc), exc, exc.__traceback__)
            else:
                print(f"[DEBUG] Task {task.get_name()} completed successfully.", flush=True)
    except Exception as callback_err:
        print(f"[ERROR] Error in task done callback: {callback_err}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start background tasks
    print("[LIFESPAN] Starting background tasks...", flush=True)
    task1 = asyncio.create_task(_state_broadcast_loop(), name="state_broadcast_loop")
    task2 = asyncio.create_task(_log_broadcast_loop(), name="log_broadcast_loop")
    background_tasks.add(task1)
    background_tasks.add(task2)
    task1.add_done_callback(_task_done_callback)
    task2.add_done_callback(_task_done_callback)
    yield
    task1.cancel()
    task2.cancel()


async def _state_broadcast_loop():
    """Push full state snapshot to all connected WebSocket clients every 2 seconds."""
    print(f"[DEBUG] _state_broadcast_loop started! (id: {id(active_websockets)})", flush=True)
    while True:
        await asyncio.sleep(2)
        if not active_websockets:
            continue
        try:
            # print(f"[DEBUG] Broadcasting state to {len(active_websockets)} WS clients...", flush=True)
            state = await asyncio.get_event_loop().run_in_executor(None, get_all_state)
            runner_statuses = process_manager.get_all_runner_statuses()
            training = process_manager.get_training_status()
            backtest = process_manager.get_backtest_status()

            message = json.dumps({
                "type": "state_update",
                **state,
                "runner_status": runner_statuses,
                "training": training,
                "backtest": backtest,
            })

            dead = set()
            for ws in list(active_websockets):
                try:
                    await asyncio.wait_for(ws.send_text(message), timeout=1.0)
                except asyncio.TimeoutError:
                    print(f"[DEBUG] WS send timeout, dropping zombie", flush=True)
                    dead.add(ws)
                except Exception as ws_err:
                    print(f"[DEBUG] WS send error: {ws_err}", flush=True)
                    dead.add(ws)
            if dead:
                print(f"[DEBUG] Removing {len(dead)} dead websockets", flush=True)
                active_websockets.difference_update(dead)
        except Exception as e:
            print(f"[ERROR] Exception in _state_broadcast_loop: {e}", flush=True)
            import traceback
            traceback.print_exc()


async def _log_broadcast_loop():
    """Push new log lines to all connected WebSocket clients every 0.5 seconds."""
    print("[DEBUG] _log_broadcast_loop started!", flush=True)
    # Track last-sent index per channel globally (simple approach: broadcast to all)
    channel_idx: dict[str, int] = {ch: 0 for ch in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "Training", "Backtest"]}

    while True:
        await asyncio.sleep(0.5)
        if not active_websockets:
            continue
        try:
            for channel in channel_idx:
                result = process_manager.get_log_lines(channel, since_idx=channel_idx[channel])
                new_lines = result["lines"]
                channel_idx[channel] = result["current_idx"]

                if not new_lines:
                    continue

                message = json.dumps({
                    "type": "log_lines",
                    "channel": channel,
                    "lines": new_lines,
                })
                dead = set()
                for ws in list(active_websockets):
                    try:
                        await ws.send_text(message)
                    except Exception:
                        dead.add(ws)
                if dead:
                    active_websockets.difference_update(dead)
        except Exception:
            pass


# ── App ──────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Neuronova Command",
    description="Live trading dashboard for Neuronova — monitor, control, retrain.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── WebSocket ────────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    active_websockets.add(ws)
    print(f"[DEBUG] WS connection accepted. Total active: {len(active_websockets)} (id: {id(active_websockets)})", flush=True)

    # Send initial log buffers on connect
    try:
        for channel in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "Training", "Backtest"]:
            recent = process_manager.get_recent_logs(channel, n=100)
            if recent:
                await ws.send_text(json.dumps({
                    "type": "log_lines",
                    "channel": channel,
                    "lines": recent,
                }))
        # Keep alive — wait for disconnect
        while True:
            await ws.receive_text()
    except WebSocketDisconnect as e:
        print(f"[DEBUG] WS disconnected (WebSocketDisconnect): {e}", flush=True)
    except Exception as e:
        print(f"[DEBUG] WS connection error: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        active_websockets.discard(ws)
        print(f"[DEBUG] WS discarded. Remaining active: {len(active_websockets)}", flush=True)


# ── REST: State ───────────────────────────────────────────────────────────────────

@app.get("/api/state")
async def api_state():
    """Full state snapshot: positions + KPIs for all 3 symbols."""
    state = await asyncio.get_event_loop().run_in_executor(None, get_all_state)
    runner_statuses = process_manager.get_all_runner_statuses()
    training = process_manager.get_training_status()
    backtest = process_manager.get_backtest_status()
    return JSONResponse({**state, "runner_status": runner_statuses, "training": training, "backtest": backtest})


@app.get("/api/trades/{symbol}")
async def api_trades(symbol: str, months_back: int = 2):
    """Closed trade history from monthly CSV files."""
    if symbol not in SYMBOLS:
        return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
    trades = await asyncio.get_event_loop().run_in_executor(
        None, lambda: get_monthly_trades(symbol, months_back)
    )
    return JSONResponse({"symbol": symbol, "trades": trades, "count": len(trades)})


@app.get("/api/kpis/{symbol}")
async def api_kpis(symbol: str):
    """KPI metrics for a symbol."""
    if symbol not in SYMBOLS:
        return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
    kpis = await asyncio.get_event_loop().run_in_executor(None, lambda: get_kpis(symbol))
    return JSONResponse(kpis)


@app.get("/api/equity/{symbol}")
async def api_equity(symbol: str):
    """Equity curve data for Chart.js."""
    if symbol not in SYMBOLS:
        return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
    curve = await asyncio.get_event_loop().run_in_executor(None, lambda: get_equity_curve(symbol))
    return JSONResponse({"symbol": symbol, "curve": curve})


@app.get("/api/logs/{channel}")
async def api_logs(channel: str, n: int = 200):
    """Recent log lines for a channel."""
    valid = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "Training", "Backtest"]
    if channel not in valid:
        return JSONResponse({"error": f"Unknown channel: {channel}"}, status_code=400)
    lines = process_manager.get_recent_logs(channel, n=n)
    return JSONResponse({"channel": channel, "lines": lines})


# ── REST: Runner Control ──────────────────────────────────────────────────────────

@app.post("/api/runner/start/{symbol}")
async def api_runner_start(symbol: str):
    if symbol not in SYMBOLS:
        return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: process_manager.start_runner(symbol)
    )
    return JSONResponse(result)


@app.post("/api/runner/stop/{symbol}")
async def api_runner_stop(symbol: str):
    if symbol not in SYMBOLS:
        return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: process_manager.stop_runner(symbol)
    )
    return JSONResponse(result)


@app.get("/api/runner/status")
async def api_runner_status():
    return JSONResponse(process_manager.get_all_runner_statuses())


# ── REST: Training Control ────────────────────────────────────────────────────────

@app.post("/api/train/all")
async def api_train_all(symbol: Optional[str] = None):
    extra_args = ["--symbols", symbol] if symbol and symbol != "ALL" else None
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: process_manager.start_training("all", extra_args)
    )
    return JSONResponse(result)


@app.post("/api/train/meta-king")
async def api_train_meta_king(symbol: Optional[str] = None):
    extra_args = ["--symbols", symbol] if symbol and symbol != "ALL" else None
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: process_manager.start_training("meta_king", extra_args)
    )
    return JSONResponse(result)


@app.post("/api/train/specialist/{name}")
async def api_train_specialist(name: str, symbol: Optional[str] = None):
    valid_specialists = [k for k in SPECIALIST_SCRIPTS if k not in ("all", "meta_king")]
    if name not in valid_specialists:
        return JSONResponse(
            {"error": f"Unknown specialist: {name}. Valid: {valid_specialists}"},
            status_code=400
        )
    if symbol and symbol != "ALL":
        extra_args = ["--symbol" if name == "darwin" else "--symbols", symbol]
    else:
        extra_args = None
    result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: process_manager.start_training(name, extra_args)
    )
    return JSONResponse(result)


@app.post("/api/train/stop")
async def api_train_stop():
    result = await asyncio.get_event_loop().run_in_executor(
        None, process_manager.stop_training
    )
    return JSONResponse(result)


@app.get("/api/train/status")
async def api_train_status():
    return JSONResponse(process_manager.get_training_status())


# ── REST: Backtest Control ────────────────────────────────────────────────────────

@app.post("/api/backtest/run")
async def api_backtest_run(
    model: str,
    symbol: str,
    interval: str = "15m",
    tp: float = 0.015,
    sl: float = 0.005,
    conf_min: float = 0.60,
    use_dynamic: bool = False,
    tp_mult: float = 1.5,
    sl_mult: float = 2.0
):
    if symbol not in SYMBOLS:
        normalized = symbol.replace("/", "").replace(":USDT", "").replace(":", "")
        if normalized in SYMBOLS:
            symbol = normalized
        else:
            return JSONResponse({"error": f"Unknown symbol: {symbol}"}, status_code=400)
            
    result = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: process_manager.start_backtest(
            model=model,
            symbol=symbol,
            interval=interval,
            tp=tp,
            sl=sl,
            conf_min=conf_min,
            use_dynamic=use_dynamic,
            tp_mult=tp_mult,
            sl_mult=sl_mult
        )
    )
    return JSONResponse(result)


@app.post("/api/backtest/stop")
async def api_backtest_stop():
    result = await asyncio.get_event_loop().run_in_executor(
        None, process_manager.stop_backtest
    )
    return JSONResponse(result)


@app.get("/api/backtest/status")
async def api_backtest_status():
    return JSONResponse(process_manager.get_backtest_status())


@app.get("/api/backtest/results")
async def api_backtest_results(model: str, symbol: str, interval: str = "15m"):
    normalized = symbol.replace("/", "").replace(":USDT", "").replace(":", "")
    report_file = os.path.join(PROJECT_ROOT, "Neuronova", "reporting", f"backtest_{model}_{normalized}_{interval}.csv")
    if not os.path.exists(report_file):
        return JSONResponse({"error": f"No backtest results found for model {model} on {normalized}"}, status_code=404)
        
    try:
        import pandas as pd
        df = pd.read_csv(report_file)
        if df.empty:
            return JSONResponse({"error": "Empty report file"}, status_code=500)
        metrics = df.iloc[0].to_dict()
        safe_metrics = {}
        for k, v in metrics.items():
            if hasattr(v, "item"):
                safe_metrics[k] = v.item()
            elif isinstance(v, float) and (pd.isna(v) or np.isinf(v)):
                safe_metrics[k] = None
            else:
                safe_metrics[k] = v
        return JSONResponse(safe_metrics)
    except Exception as e:
        return JSONResponse({"error": f"Failed to parse report file: {e}"}, status_code=500)


# ── Static files (served last to avoid catching API routes) ───────────────────────

# Mount the reporting directory so the dashboard can load generated plots
app.mount("/api/reporting", StaticFiles(directory=os.path.join(PROJECT_ROOT, "Neuronova", "reporting")), name="reporting")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
